CREATE OR REPLACE VIEW lade_analytics.vw_hourly_demand_analysis AS
SELECT
    city_name,
    pickup_hour AS hour_of_day,
    COUNT(*) AS total_pickups,
    COUNT(DISTINCT delivery_user_id) AS total_couriers,
    ROUND(
        AVG(pickup_duration_mins), 2
    ) AS avg_pickup_mins,
    SUM(is_delayed) AS delayed_pickups,
    ROUND(
        100.0 * SUM(is_delayed) / COUNT(*), 2
    ) AS delay_pct,
    ROUND(
        1.0 * COUNT(*) /
        NULLIF(COUNT(DISTINCT delivery_user_id), 0),
        2
    ) AS pickups_per_courier
FROM lade_analytics.pickup
GROUP BY city_name, pickup_hour;