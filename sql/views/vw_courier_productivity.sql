CREATE OR REPLACE VIEW lade_analytics.vw_courier_productivity AS
SELECT
    city_name,
    delivery_user_id AS courier_id,
    COUNT(*) AS total_deliveries,
    COUNT(DISTINCT CAST(delivery_date AS DATE)) AS active_days,
    ROUND(
        1.0 * COUNT(*) /
        NULLIF(COUNT(DISTINCT CAST(delivery_date AS DATE)), 0),
        2
    ) AS deliveries_per_day,
    ROUND(
        AVG(delivery_duration_mins), 2
    ) AS avg_delivery_mins,
    SUM(is_duration_anomaly) AS anomalous_records,
    ROUND(
        100.0 * SUM(is_duration_anomaly) / COUNT(*), 2
    ) AS anomaly_pct
FROM lade_analytics.delivery
GROUP BY city_name, delivery_user_id;