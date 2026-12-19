CREATE EXTERNAL TABLE IF NOT EXISTS lade_analytics.pickup (
    `order_id` STRING,
    `from_dipan_id` STRING,
    `from_city_name` STRING,
    `delivery_user_id` STRING,
    `accept_time` TIMESTAMP,
    `book_start_time` TIMESTAMP,
    `expect_got_time` TIMESTAMP,
    `poi_lng` DOUBLE,
    `poi_lat` DOUBLE,
    `aoi_id` STRING,
    `typecode` STRING,
    `got_time` TIMESTAMP,
    `ds` BIGINT,
    `pickup_duration_mins` DOUBLE,
    `pickup_delay_mins` DOUBLE,
    `is_duration_anomaly` BIGINT,
    `is_delayed` BIGINT,
    `is_on_time` BIGINT,
    `pickup_month` INT,
    `pickup_day` STRING,
    `pickup_hour` INT,
    `pickup_date` TIMESTAMP,
    `risk_category` STRING,
    `city_name` STRING
)
STORED AS PARQUET
LOCATION 's3://lade-analytics-data-lake/pickup/';