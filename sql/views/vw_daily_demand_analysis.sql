CREATE OR REPLACE VIEW lade_analytics.vw_daily_demand_analysis AS
SELECT
    city_name,
    CAST(pickup_date AS DATE) AS activity_date,
    pickup_day,
    COUNT(*) AS total_pickups,
    COUNT(DISTINCT delivery_user_id) AS active_couriers,
    SUM(is_delayed) AS delayed_pickups,
    ROUND(
        AVG(pickup_duration_mins), 2
    ) AS avg_pickup_mins,
    ROUND(
        100.0 * SUM(is_delayed) / COUNT(*), 2
    ) AS delay_pct,
    ROUND(
        1.0 * COUNT(*) /
        NULLIF(COUNT(DISTINCT delivery_user_id), 0),
        2
    ) AS pickups_per_courier
FROM lade_analytics.pickup
GROUP BY
    city_name,
    CAST(pickup_date AS DATE),
    pickup_day;