CREATE OR REPLACE VIEW lade_analytics.vw_city_pickup_performance AS
SELECT
    city_name,
    COUNT(*) AS total_pickups,
    COUNT(DISTINCT delivery_user_id) AS total_couriers,
    ROUND(AVG(pickup_duration_mins), 2) AS avg_pickup_mins,
    SUM(is_delayed) AS delayed_pickups,
    SUM(is_on_time) AS on_time_pickups,
    ROUND(
        100.0 * SUM(is_on_time) / COUNT(*), 2
    ) AS on_time_pct,
    ROUND(
        100.0 * SUM(is_delayed) / COUNT(*), 2
    ) AS delay_pct,
    SUM(is_duration_anomaly) AS anomalous_records
FROM lade_analytics.pickup
GROUP BY city_name;