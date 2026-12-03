-- Таблица исходных данных
CREATE TABLE IF NOT EXISTS sales_history (
    id SERIAL PRIMARY KEY,
    month DOUBLE PRECISION NOT NULL,
    sales DOUBLE PRECISION NOT NULL,
    price DOUBLE PRECISION NOT NULL,
    user_rating DOUBLE PRECISION NOT NULL,
    user_id INTEGER NOT NULL
);

-- Таблица сегментов пользователей (обновляется через UNNEST + UPSERT)
CREATE TABLE IF NOT EXISTS user_clusters (
    user_id INTEGER PRIMARY KEY,
    cluster INTEGER NOT NULL,
    avg_price DOUBLE PRECISION NOT NULL,
    avg_rating DOUBLE PRECISION NOT NULL,
    updated_at BIGINT NOT NULL
);

-- Таблица истории прогнозов
CREATE TABLE IF NOT EXISTS sales_predictions (
    id SERIAL PRIMARY KEY,
    month DOUBLE PRECISION NOT NULL,
    price DOUBLE PRECISION NOT NULL,
    user_rating DOUBLE PRECISION NOT NULL,
    predicted_sales DOUBLE PRECISION NOT NULL,
    model_version BIGINT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Тестовые данные для первичного запуска
INSERT INTO sales_history (month, sales, price, user_rating, user_id) VALUES
(1.0, 1200.0, 450.0, 4.8, 101),
(2.0, 1350.0, 460.0, 4.9, 102),
(3.0, 1100.0, 440.0, 4.2, 101),
(4.0, 1500.0, 500.0, 4.7, 103)
ON CONFLICT DO NOTHING;
