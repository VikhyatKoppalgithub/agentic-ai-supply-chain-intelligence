CREATE OR REPLACE VIEW lade_analytics.vw_pickup_risk_analysis AS
SELECT
    city_name,
    risk_category,
    COUNT(*) AS total_pickups,
    SUM(is_delayed) AS delayed_pickups,
    ROUND(AVG(pickup_delay_mins), 2) AS avg_delay_mins,
    ROUND(MAX(pickup_delay_mins), 2) AS max_delay_mins,
    ROUND(
        100.0 * COUNT(*) /
        SUM(COUNT(*)) OVER (PARTITION BY city_name),
        2
    ) AS category_pct
FROM lade_analytics.pickup
GROUP BY city_name, risk_category;