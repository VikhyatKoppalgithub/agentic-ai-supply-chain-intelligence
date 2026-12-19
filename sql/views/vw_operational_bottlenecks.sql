CREATE OR REPLACE VIEW lade_analytics.vw_operational_bottlenecks AS
SELECT
    city_name,
    pickup_hour AS hour_of_day,
    COUNT(*) AS total_pickups,
    COUNT(DISTINCT delivery_user_id) AS total_couriers,
    SUM(is_delayed) AS delayed_pickups,
    ROUND(
        100.0 * SUM(is_delayed) / COUNT(*), 2
    ) AS delay_pct,
    ROUND(
        AVG(
            CASE WHEN is_delayed = 1
            THEN pickup_delay_mins END
        ), 2
    ) AS avg_late_pickup_mins,
    SUM(
        CASE WHEN risk_category = 'Critical Risk'
        THEN 1 ELSE 0 END
    ) AS critical_risk_pickups
FROM lade_analytics.pickup
GROUP BY city_name, pickup_hour
HAVING COUNT(*) >= 100;