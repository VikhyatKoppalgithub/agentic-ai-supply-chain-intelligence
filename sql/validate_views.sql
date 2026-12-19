SELECT
    'vw_city_delivery_performance' AS view_name,
    COUNT(*) AS row_count
FROM lade_analytics.vw_city_delivery_performance
UNION ALL
SELECT
    'vw_city_pickup_performance' AS view_name,
    COUNT(*) AS row_count
FROM lade_analytics.vw_city_pickup_performance
UNION ALL
SELECT
    'vw_pickup_risk_analysis' AS view_name,
    COUNT(*) AS row_count
FROM lade_analytics.vw_pickup_risk_analysis
UNION ALL
SELECT
    'vw_courier_productivity' AS view_name,
    COUNT(*) AS row_count
FROM lade_analytics.vw_courier_productivity
UNION ALL
SELECT
    'vw_hourly_demand_analysis' AS view_name,
    COUNT(*) AS row_count
FROM lade_analytics.vw_hourly_demand_analysis
UNION ALL
SELECT
    'vw_daily_demand_analysis' AS view_name,
    COUNT(*) AS row_count
FROM lade_analytics.vw_daily_demand_analysis
UNION ALL
SELECT
    'vw_operational_bottlenecks' AS view_name,
    COUNT(*) AS row_count
FROM lade_analytics.vw_operational_bottlenecks
UNION ALL
SELECT
    'vw_capacity_planning' AS view_name,
    COUNT(*) AS row_count
FROM lade_analytics.vw_capacity_planning
ORDER BY view_name;