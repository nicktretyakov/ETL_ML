# Product Analytics ML API (Rust)

Сервис продуктовой аналитики и машинного обучения в реальном времени на Rust (`Axum` + `Polars` + `SmartCore` + `SQLx`).

## Возможности
- **ETL и агрегация:** Ленивые вычисления и группировка профилей пользователей через Polars.
- **ML-модели:** Градиентный бустинг (`GradientBoostingRegressor`) для прогноза продаж и `K-Means` для кластеризации пользователей.
- **PostgreSQL & Parquet:** Выгрузка исходных данных из БД, массовая запись кластеров через `UNNEST` (UPSERT), асинхронное логирование прогнозов и экспорт в `.parquet`.
- **Hot-Reload без даунтайма:** Атомарная подмена модели через `tokio::sync::RwLock` по HTTP-триггеру (`POST /reload`) или изменению файла `retrain.trigger` (`notify`).
- **Мониторинг:** Встроенный экспортер метрик Prometheus (`GET /metrics`).

## Быстрый старт

1. Примените миграцию к вашей базе PostgreSQL:
   ```bash
   psql -U postgres -d analytics_db -f migrations/001_init.sql
   ```

2. Запустите сервер:
   ```bash
   DATABASE_URL="postgres://postgres:postgres@localhost:5432/analytics_db" cargo run --release
   ```

3. Примеры запросов:
   - Прогноз продаж:
     ```bash
     curl -X POST http://localhost:3000/predict \
          -H "Content-Type: application/json" \
          -d '{"month": 13.0, "price": 499.0, "user_rating": 4.7}'
     ```
   - Принудительное обновление модели:
     ```bash
     curl -X POST http://localhost:3000/reload
     ```
   - Метрики Prometheus:
     ```bash
     curl http://localhost:3000/metrics
     ```
