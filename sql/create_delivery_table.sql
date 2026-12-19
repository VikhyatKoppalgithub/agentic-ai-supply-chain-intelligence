CREATE EXTERNAL TABLE IF NOT EXISTS lade_analytics.delivery (
    `order_id` STRING,
    `from_dipan_id` STRING,
    `from_city_name` STRING,
    `delivery_user_id` STRING,
    `poi_lng` DOUBLE,
    `poi_lat` DOUBLE,
    `aoi_id` STRING,
    `typecode` STRING,
    `receipt_time` TIMESTAMP,
    `receipt_lng` DOUBLE,
    `receipt_lat` DOUBLE,
    `sign_time` TIMESTAMP,
    `ds` BIGINT,
    `delivery_duration_mins` DOUBLE,
    `is_duration_anomaly` BIGINT,
    `delivery_month` INT,
    `delivery_day` STRING,
    `delivery_hour` INT,
    `delivery_date` TIMESTAMP,
    `city_name` STRING,
    `is_post_period_delivery` BIGINT
)
STORED AS PARQUET
LOCATION 's3://lade-analytics-data-lake/delivery/';