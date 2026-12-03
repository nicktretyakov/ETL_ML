use anyhow::{Context, Result};
use axum::{
    extract::State,
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use metrics::{counter, describe_counter, describe_gauge, describe_histogram, gauge, histogram};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use smartcore::cluster::kmeans::{KMeans, KMeansParameters};
use smartcore::ensemble::random_forest_regressor::{
    RandomForestRegressor, RandomForestRegressorParameters,
};
use smartcore::linalg::basic::matrix::DenseMatrix;
use sqlx::{postgres::PgPoolOptions, FromRow, PgPool};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, RwLock};

type RegressionModel = RandomForestRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>>;
type SharedState = Arc<RwLock<ModelBundle>>;

#[derive(Clone)]
struct Scaler {
    max_price: f64,
    max_rating: f64,
}

#[derive(Serialize, Clone)]
struct UserCluster {
    user_id: i32,
    cluster: usize,
    avg_price: f64,
    avg_rating: f64,
}

struct ModelBundle {
    model: RegressionModel,
    scaler: Scaler,
    clusters: Vec<UserCluster>,
    updated_at: u64,
    rows_processed: usize,
}

#[derive(FromRow)]
struct SalesRow {
    month: f64,
    sales: f64,
    price: f64,
    user_rating: f64,
    user_id: i32,
}

#[derive(Deserialize)]
struct PredictRequest {
    month: f64,
    price: f64,
    user_rating: f64,
}

#[derive(Serialize)]
struct PredictResponse {
    predicted_sales: f64,
    model_version_timestamp: u64,
}

#[derive(Serialize)]
struct ReloadResponse {
    status: String,
    updated_at: u64,
    rows_processed: usize,
}

/// Инициализация регистратора метрик Prometheus
fn setup_metrics() -> Result<PrometheusHandle> {
    let handle = PrometheusBuilder::new()
        .install_recorder()
        .context("Не удалось установить Prometheus recorder")?;

    describe_histogram!(
        "ml_inference_duration_seconds",
        "Время выполнения инференса модели в секундах"
    );
    describe_counter!(
        "ml_retrains_total",
        "Общее количество циклов переобучения модели"
    );
    describe_gauge!(
        "ml_watcher_worker_status",
        "Статус фонового воркера отслеживания файлов (1 = активен, 0 = остановлен)"
    );
    describe_gauge!(
        "ml_active_clusters_count",
        "Количество актуальных пользователей в кластерах"
    );

    Ok(handle)
}

/// 1. Чтение исходных данных из PostgreSQL в Polars DataFrame
async fn fetch_dataframe_from_pg(pool: &PgPool) -> Result<DataFrame> {
    let rows = sqlx::query_as::<_, SalesRow>(
        "SELECT month, sales, price, user_rating, user_id FROM sales_history",
    )
    .fetch_all(pool)
    .await
    .context("Ошибка чтения из sales_history")?;

    let len = rows.len();
    let mut months = Vec::with_capacity(len);
    let mut sales = Vec::with_capacity(len);
    let mut prices = Vec::with_capacity(len);
    let mut ratings = Vec::with_capacity(len);
    let mut user_ids = Vec::with_capacity(len);

    for r in rows {
        months.push(r.month);
        sales.push(r.sales);
        prices.push(r.price);
        ratings.push(r.user_rating);
        user_ids.push(r.user_id);
    }

    DataFrame::new(vec![
        Series::new("month", months),
        Series::new("sales", sales),
        Series::new("price", prices),
        Series::new("user_rating", ratings),
        Series::new("user_id", user_ids),
    ])
    .context("Ошибка сборки Polars DataFrame")
}

/// 2. Массовая запись кластеров обратно в PostgreSQL через UNNEST
async fn save_clusters_to_pg(
    pool: &PgPool,
    clusters: &[UserCluster],
    updated_at: u64,
) -> Result<()> {
    if clusters.is_empty() {
        return Ok(());
    }

    let len = clusters.len();
    let mut user_ids = Vec::with_capacity(len);
    let mut cluster_ids = Vec::with_capacity(len);
    let mut avg_prices = Vec::with_capacity(len);
    let mut avg_ratings = Vec::with_capacity(len);
    let timestamps = vec![updated_at as i64; len];

    for c in clusters {
        user_ids.push(c.user_id);
        cluster_ids.push(c.cluster as i32);
        avg_prices.push(c.avg_price);
        avg_ratings.push(c.avg_rating);
    }

    sqlx::query(
        r#"
        INSERT INTO user_clusters (user_id, cluster, avg_price, avg_rating, updated_at)
        SELECT * FROM UNNEST($1::int4[], $2::int4[], $3::float8[], $4::float8[], $5::int8[])
        ON CONFLICT (user_id) DO UPDATE SET
            cluster = EXCLUDED.cluster,
            avg_price = EXCLUDED.avg_price,
            avg_rating = EXCLUDED.avg_rating,
            updated_at = EXCLUDED.updated_at
        "#,
    )
    .bind(&user_ids)
    .bind(&cluster_ids)
    .bind(&avg_prices)
    .bind(&avg_ratings)
    .bind(&timestamps)
    .execute(pool)
    .await
    .context("Ошибка пакетной вставки кластеров через UNNEST")?;

    Ok(())
}

/// 3. ETL и обучение моделей в блокирующем потоке
fn train_models_from_df(raw_df: DataFrame, parquet_out_path: &str) -> Result<ModelBundle> {
    let lf = raw_df.lazy().drop_nulls(None);

    let df = lf
        .clone()
        .select([
            col("month"),
            col("sales"),
            col("price"),
            col("user_rating"),
        ])
        .collect()?;

    let rows_processed = df.height();
    if rows_processed == 0 {
        anyhow::bail!("Таблица sales_history пуста");
    }

    let months = df.column("month")?.f64()?;
    let sales = df.column("sales")?.f64()?;
    let prices = df.column("price")?.f64()?;
    let ratings = df.column("user_rating")?.f64()?;

    let max_price = prices.max().unwrap_or(1.0).max(1e-9);
    let max_rating = ratings.max().unwrap_or(1.0).max(1e-9);

    let mut x_rows = Vec::with_capacity(rows_processed);
    let mut y_vec = Vec::with_capacity(rows_processed);

    for i in 0..rows_processed {
        if let (Some(m), Some(s), Some(p), Some(r)) =
            (months.get(i), sales.get(i), prices.get(i), ratings.get(i))
        {
            x_rows.push(vec![m, p / max_price, r / max_rating]);
            y_vec.push(s);
        }
    }

    let x_matrix = DenseMatrix::from_2d_vec(&x_rows);
    let model = RandomForestRegressor::fit(
        &x_matrix,
        &y_vec,
        RandomForestRegressorParameters::default(),
    )
    .context("Ошибка обучения RandomForestRegressor")?;

    let mut user_df = lf
        .group_by([col("user_id")])
        .agg([
            col("price").mean().alias("avg_price"),
            col("user_rating").mean().alias("avg_rating"),
        ])
        .collect()?;

    let u_ids = user_df.column("user_id")?.i32()?;
    let avg_prices = user_df.column("avg_price")?.f64()?;
    let avg_ratings = user_df.column("avg_rating")?.f64()?;

    let mut cluster_features = Vec::with_capacity(user_df.height());
    let mut raw_users = Vec::with_capacity(user_df.height());

    for i in 0..user_df.height() {
        if let (Some(uid), Some(ap), Some(ar)) = (u_ids.get(i), avg_prices.get(i), avg_ratings.get(i)) {
            cluster_features.push(vec![ar, ap]);
            raw_users.push((uid, ap, ar));
        }
    }

    let k = 3.min(cluster_features.len()).max(1);
    let cluster_matrix = DenseMatrix::from_2d_vec(&cluster_features);

    let kmeans: KMeans<f64, usize, DenseMatrix<f64>, Vec<usize>> =
        KMeans::fit(&cluster_matrix, KMeansParameters::default().with_k(k))?;
    let predicted_clusters: Vec<usize> = kmeans.predict(&cluster_matrix)?;

    let cluster_series = Series::new(
        "cluster",
        predicted_clusters.iter().map(|&c| c as u32).collect::<Vec<u32>>(),
    );
    user_df.with_column(cluster_series)?;

    let mut out_file = File::create(parquet_out_path)?;
    ParquetWriter::new(&mut out_file).finish(&mut user_df)?;

    let clusters = raw_users
        .into_iter()
        .zip(predicted_clusters.into_iter())
        .map(|((user_id, avg_price, avg_rating), cluster)| UserCluster {
            user_id,
            cluster,
            avg_price,
            avg_rating,
        })
        .collect();

    let updated_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    Ok(ModelBundle {
        model,
        scaler: Scaler { max_price, max_rating },
        clusters,
        updated_at,
        rows_processed,
    })
}

/// 4. Полный цикл Hot-Reload с сохранением в PostgreSQL и обновлением метрик
async fn perform_hot_reload(
    pool: &PgPool,
    state: &SharedState,
    parquet_path: String,
) -> Result<(u64, usize)> {
    let result: Result<(u64, usize)> = async {
        let df = fetch_dataframe_from_pg(pool).await?;

        let new_bundle =
            tokio::task::spawn_blocking(move || train_models_from_df(df, &parquet_path))
                .await
                .context("Ошибка фонового потока обучения")??;

        save_clusters_to_pg(pool, &new_bundle.clusters, new_bundle.updated_at).await?;

        let ts = new_bundle.updated_at;
        let rows = new_bundle.rows_processed;
        let clusters_len = new_bundle.clusters.len() as f64;

        let mut guard = state.write().await;
        *guard = new_bundle;

        gauge!("ml_active_clusters_count").set(clusters_len);
        Ok((ts, rows))
    }
    .await;

    match &result {
        Ok(_) => counter!("ml_retrains_total", "status" => "success").increment(1),
        Err(_) => counter!("ml_retrains_total", "status" => "error").increment(1),
    }

    result
}

/// 5. Фоновый воркер отслеживания файла с мониторингом статуса
async fn watch_trigger_file(
    trigger_path: String,
    pool: PgPool,
    state: SharedState,
    parquet_path: String,
) -> Result<()> {
    if !Path::new(&trigger_path).exists() {
        File::create(&trigger_path)?;
    }

    let (tx, mut rx) = mpsc::channel(16);

    let mut watcher = RecommendedWatcher::new(
        move |res: notify::Result<Event>| {
            if let Ok(event) = res {
                if matches!(event.kind, EventKind::Modify(_) | EventKind::Create(_)) {
                    let _ = tx.blocking_send(());
                }
            }
        },
        notify::Config::default(),
    )?;

    watcher.watch(Path::new(&trigger_path), RecursiveMode::NonRecursive)?;
    gauge!("ml_watcher_worker_status").set(1.0);
    println!("[Watcher] Отслеживание '{}' активно", trigger_path);

    while rx.recv().await.is_some() {
        tokio::time::sleep(Duration::from_millis(500)).await;
        while rx.try_recv().is_ok() {}

        println!("[Watcher] Перезапуск ETL и переобучение...");
        if let Err(e) = perform_hot_reload(&pool, &state, parquet_path.clone()).await {
            eprintln!("[Watcher] Ошибка при обновлении модели: {:?}", e);
        }
    }

    gauge!("ml_watcher_worker_status").set(0.0);
    Ok(())
}

// --- HTTP Handlers (Axum) ---

struct AppContext {
    state: SharedState,
    pool: PgPool,
    parquet_path: String,
    metrics_handle: PrometheusHandle,
}

async fn predict_handler(
    State(ctx): State<Arc<AppContext>>,
    Json(payload): Json<PredictRequest>,
) -> Result<Json<PredictResponse>, (StatusCode, String)> {
    let start_time = Instant::now();

    let (predicted_sales, model_version) = {
        let guard = ctx.state.read().await;
        let input = DenseMatrix::from_2d_vec(&vec![vec![
            payload.month,
            payload.price / guard.scaler.max_price,
            payload.user_rating / guard.scaler.max_rating,
        ]]);

        let prediction = guard
            .model
            .predict(&input)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

        (prediction[0], guard.updated_at)
    };

    let elapsed = start_time.elapsed().as_secs_f64();
    histogram!("ml_inference_duration_seconds").record(elapsed);

    let pool_clone = ctx.pool.clone();
    let req_month = payload.month;
    let req_price = payload.price;
    let req_rating = payload.user_rating;

    tokio::spawn(async move {
        let res = sqlx::query(
            "INSERT INTO sales_predictions (month, price, user_rating, predicted_sales, model_version) VALUES ($1, $2, $3, $4, $5)",
        )
        .bind(req_month)
        .bind(req_price)
        .bind(req_rating)
        .bind(predicted_sales)
        .bind(model_version as i64)
        .execute(&pool_clone)
        .await;

        if let Err(e) = res {
            eprintln!("[DB] Не удалось сохранить лог прогноза: {:?}", e);
        }
    });

    Ok(Json(PredictResponse {
        predicted_sales,
        model_version_timestamp: model_version,
    }))
}

async fn clusters_handler(State(ctx): State<Arc<AppContext>>) -> Json<Vec<UserCluster>> {
    let guard = ctx.state.read().await;
    Json(guard.clusters.clone())
}

async fn reload_handler(
    State(ctx): State<Arc<AppContext>>,
) -> Result<Json<ReloadResponse>, (StatusCode, String)> {
    let (updated_at, rows_processed) =
        perform_hot_reload(&ctx.pool, &ctx.state, ctx.parquet_path.clone())
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(ReloadResponse {
        status: "Данные обновлены, кластеры записаны в PostgreSQL и Parquet".to_string(),
        updated_at,
        rows_processed,
    }))
}

async fn metrics_handler(State(ctx): State<Arc<AppContext>>) -> String {
    ctx.metrics_handle.render()
}

#[tokio::main]
async fn main() -> Result<()> {
    let metrics_handle = setup_metrics()?;

    let db_url = std::env::var("DATABASE_URL")
        .unwrap_or_else(|_| "postgres://postgres:postgres@localhost:5432/analytics_db".to_string());
    let parquet_path = "user_clusters.parquet".to_string();
    let trigger_file = "retrain.trigger".to_string();

    println!("Подключение к PostgreSQL...");
    let pool = PgPoolOptions::new()
        .max_connections(10)
        .connect(&db_url)
        .await
        .context("Не удалось подключиться к PostgreSQL")?;

    println!("Первичная загрузка данных и обучение...");
    let initial_df = fetch_dataframe_from_pg(&pool).await?;
    let initial_bundle = train_models_from_df(initial_df, &parquet_path)?;

    save_clusters_to_pg(&pool, &initial_bundle.clusters, initial_bundle.updated_at).await?;
    gauge!("ml_active_clusters_count").set(initial_bundle.clusters.len() as f64);
    counter!("ml_retrains_total", "status" => "success").increment(1);

    let shared_state: SharedState = Arc::new(RwLock::new(initial_bundle));

    let watcher_pool = pool.clone();
    let watcher_state = Arc::clone(&shared_state);
    let watcher_parquet = parquet_path.clone();
    tokio::spawn(async move {
        if let Err(e) =
            watch_trigger_file(trigger_file, watcher_pool, watcher_state, watcher_parquet).await
        {
            eprintln!("[Watcher] Ошибка запуска: {:?}", e);
            gauge!("ml_watcher_worker_status").set(0.0);
        }
    });

    let app_ctx = Arc::new(AppContext {
        state: shared_state,
        pool,
        parquet_path,
        metrics_handle,
    });

    let app = Router::new()
        .route("/predict", post(predict_handler))
        .route("/clusters", get(clusters_handler))
        .route("/reload", post(reload_handler))
        .route("/metrics", get(metrics_handler))
        .with_state(app_ctx);

    let addr = "0.0.0.0:3000";
    println!("Сервер аналитики запущен на http://{}", addr);
    let listener = TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
