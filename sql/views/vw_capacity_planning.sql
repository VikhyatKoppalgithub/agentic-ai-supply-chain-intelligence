CREATE OR REPLACE VIEW lade_analytics.vw_capacity_planning AS
WITH daily_capacity AS (
    SELECT
        city_name,
        CAST(pickup_date AS DATE) AS activity_date,
        COUNT(*) AS total_pickups,
        COUNT(DISTINCT delivery_user_id) AS active_couriers,
        SUM(is_delayed) AS delayed_pickups
    FROM lade_analytics.pickup
    GROUP BY city_name, CAST(pickup_date AS DATE)
),

capacity_requirements AS (
    SELECT
        *,
        CAST(
            CEIL(1.0 * total_pickups / 10)
            AS BIGINT
        ) AS required_couriers
    FROM daily_capacity
)

SELECT
    city_name,
    activity_date,
    total_pickups,
    active_couriers,
    required_couriers,
    ROUND(
        1.0 * total_pickups /
        NULLIF(active_couriers, 0), 2
    ) AS actual_productivity,
    required_couriers - active_couriers AS capacity_gap,
    delayed_pickups,
    ROUND(
        100.0 * delayed_pickups / total_pickups, 2
    ) AS delay_pct,
    CASE
        WHEN required_couriers > active_couriers
            THEN 'Capacity Shortage'
        WHEN required_couriers < active_couriers
            THEN 'Surplus Capacity'
        ELSE 'Balanced Capacity'
    END AS capacity_status
FROM capacity_requirements;