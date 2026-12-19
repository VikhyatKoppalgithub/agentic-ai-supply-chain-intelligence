CREATE OR REPLACE VIEW lade_analytics.vw_city_delivery_performance AS
SELECT
    city_name,
    COUNT(*) AS total_deliveries,
    COUNT(DISTINCT delivery_user_id) AS total_couriers,
    ROUND(AVG(delivery_duration_mins), 2) AS avg_delivery_mins,
    ROUND(
        APPROX_PERCENTILE(delivery_duration_mins, 0.5), 2
    ) AS median_delivery_mins,
    SUM(is_duration_anomaly) AS anomalous_records,
    ROUND(
        100.0 * SUM(is_duration_anomaly) / COUNT(*), 2
    ) AS anomaly_pct
FROM lade_analytics.delivery
GROUP BY city_name;