
"""Reusable LaDe Agentic AI supply chain analytics agent."""

from pathlib import Path
from typing import TypedDict, Any
import json
import math
import re
import time
import pandas as pd
import numpy as np

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from src.aws_connector import run_athena_query

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SQL_DIR = PROJECT_ROOT / "sql" / "business_analytics"

sql_queries = {
    path.stem: path.read_text(encoding="utf-8")
    for path in sorted(SQL_DIR.glob("*.sql"))
}

llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0.0
)


class AgentState(TypedDict):
    question: str
    selected_tool: str
    response: str


class FinalAgentState(TypedDict, total=False):
    question: str
    selected_tool: str
    raw_data: list[dict[str, Any]]
    validated_facts: dict[str, Any]
    structured_response: dict[str, Any]
    verified_response: dict[str, Any]
    verification_status: str
    response: str
    error: str


QUERY_DESCRIPTIONS = {'city_delivery_performance': 'Compare delivery times, volumes and anomalies across cities.',
                      'city_pickup_performance': 'Analyze pickup delays, on-time rates and pickup performance across '
                      'cities.',
                      'pickup_risk_analysis': 'Identify pickup risk categories and high-risk operations.',
                      'courier_productivity': 'Analyze individual courier workload and delivery productivity.',
                      'hourly_demand_analysis': 'Identify peak hours and hourly demand patterns.',
                      'daily_demand_analysis': 'Analyze daily order volumes and demand trends.',
                      'operational_bottlenecks': 'Identify operational inefficiencies and bottlenecks.',
                      'capacity_planning': 'Analyze workload, courier capacity and resource requirements.'}

FACT_DEPENDENCY_REGISTRY = {'city_delivery_performance': [['fastest_city', 'fastest_avg_delivery_mins'],
                                                          ['slowest_city',
                                                              'slowest_avg_delivery_mins'],
                                                          ['highest_anomaly_city', 'highest_anomaly_pct']],
                            'city_pickup_performance': [['best_on_time_city', 'best_on_time_pct'],
                                                        ['worst_on_time_city',
                                                            'worst_on_time_pct'],
                                                        ['highest_delay_city',
                                                            'highest_delay_pct'],
                                                        ['slowest_pickup_city',
                                                            'slowest_avg_pickup_mins'],
                                                        ['total_pickups',
                                                         'total_delayed_pickups',
                                                         'total_on_time_pickups',
                                                         'overall_on_time_pct']],
                            'pickup_risk_analysis': [['total_pickups', 'total_delayed_pickups', 'overall_delay_pct'],
                                                     ['total_critical_risk_pickups',
                                                      'overall_critical_risk_pct'],
                                                     ['highest_critical_risk_volume_city',
                                                      'highest_critical_risk_volume'],
                                                     ['highest_critical_risk_rate_city',
                                                      'highest_critical_risk_rate_pct'],
                                                     ['highest_avg_critical_delay_city',
                                                      'highest_avg_critical_delay_mins'],
                                                     ['maximum_recorded_delay_city', 'maximum_recorded_delay_mins']],
                            'courier_productivity': [['total_couriers',
                                                      'total_deliveries',
                                                      'total_courier_active_days',
                                                      'overall_deliveries_per_courier_day'],
                                                     ['total_anomalous_records',
                                                      'overall_anomaly_pct'],
                                                     ['highest_productivity_courier',
                                                      'highest_productivity_courier_city',
                                                      'highest_deliveries_per_day'],
                                                     ['lowest_productivity_courier',
                                                      'lowest_deliveries_per_day'],
                                                     ['highest_productivity_city',
                                                      'highest_city_deliveries_per_courier_day'],
                                                     ['lowest_productivity_city', 'lowest_city_deliveries_per_courier_day']],
                            'hourly_demand_analysis': [['total_pickups', 'total_delayed_pickups', 'overall_delay_pct'],
                                                       ['overall_peak_demand_hour',
                                                        'overall_peak_hour_pickups'],
                                                       ['lowest_observed_demand_hour',
                                                        'lowest_observed_hour_pickups'],
                                                       ['highest_delay_volume_hour',
                                                        'highest_hourly_delayed_pickups'],
                                                       ['highest_demand_city',
                                                        'highest_demand_city_hour',
                                                        'highest_city_hour_pickups'],
                                                       ['highest_workload_city',
                                                        'highest_workload_hour',
                                                        'highest_pickups_per_courier'],
                                                       ['highest_delay_rate_city',
                                                        'highest_delay_rate_hour',
                                                        'highest_city_hour_delay_pct',
                                                        'highest_delay_rate_pickup_count']],
                            'daily_demand_analysis': [['total_pickups',
                                                       'total_delayed_pickups',
                                                       'overall_delay_pct',
                                                       'total_observed_days',
                                                       'average_daily_pickups'],
                                                      ['peak_demand_date',
                                                          'peak_daily_pickups'],
                                                      ['lowest_observed_demand_date',
                                                       'lowest_daily_pickups'],
                                                      ['highest_delay_volume_date',
                                                       'highest_daily_delayed_pickups'],
                                                      ['highest_delay_rate_date',
                                                       'highest_daily_delay_pct',
                                                       'highest_delay_rate_date_pickups'],
                                                      ['highest_workload_city',
                                                       'highest_workload_date',
                                                       'highest_daily_pickups_per_courier'],
                                                      ['busiest_weekday',
                                                       'busiest_weekday_avg_pickups',
                                                       'weekday_demand_summary']],
                            'operational_bottlenecks': [['total_eligible_pickups',
                                                         'total_eligible_delayed_pickups',
                                                         'eligible_delay_pct'],
                                                        ['total_eligible_critical_risk_pickups',
                                                         'eligible_critical_risk_pct'],
                                                        ['highest_delay_volume_city',
                                                         'highest_delay_volume_hour',
                                                         'highest_city_hour_delayed_pickups'],
                                                        ['highest_delay_rate_city',
                                                         'highest_delay_rate_hour',
                                                         'highest_city_hour_delay_pct',
                                                         'highest_delay_rate_pickup_count'],
                                                        ['highest_delay_severity_city',
                                                         'highest_delay_severity_hour',
                                                         'highest_avg_late_pickup_mins',
                                                         'highest_delay_severity_delayed_pickups'],
                                                        ['highest_critical_risk_city',
                                                         'highest_critical_risk_hour',
                                                         'highest_city_hour_critical_risk_pickups']],
                            'capacity_planning': [['total_active_courier_days',
                                                   'total_required_courier_days',
                                                   'net_capacity_gap',
                                                   'total_shortage_courier_days',
                                                   'total_surplus_courier_days'],
                                                  ['capacity_shortage_groups',
                                                   'surplus_capacity_groups',
                                                   'balanced_capacity_groups',
                                                   'total_city_day_groups',
                                                   'shortage_group_pct'],
                                                  ['overall_actual_productivity',
                                                   'assumed_pickups_per_courier_day'],
                                                  ['total_pickups', 'total_delayed_pickups', 'overall_delay_pct']]}

FACT_SELECTION_GUIDANCE = {'city_delivery_performance': 'For fastest or slowest delivery cities, select the corresponding '
                           'city and average delivery duration facts. Distinguish delivery '
                           'duration from delivery volume and anomaly rates.',
                           'city_pickup_performance': 'Distinguish city-level on-time percentages from overall on-time '
                           'percentages. For best or worst performing cities, select the '
                           'corresponding city and performance metric.',
                           'pickup_risk_analysis': 'Distinguish risk counts, risk percentages and delay severity. For '
                           'critical risk pickup counts, select total_critical_risk_pickups. Do not '
                           'confuse historical risk categories with future predictions.',
                           'courier_productivity': 'City-level productivity and individual courier productivity are '
                           'different metrics. For the highest productivity city, select '
                           'highest_productivity_city and highest_city_deliveries_per_courier_day. '
                           'For the lowest productivity city, select lowest_productivity_city and '
                           'lowest_city_deliveries_per_courier_day. For the highest productivity '
                           'individual courier, select highest_productivity_courier, '
                           'highest_productivity_courier_city and highest_deliveries_per_day. Do not '
                           'use individual courier rankings to answer city-level productivity '
                           'questions.',
                           'hourly_demand_analysis': 'Distinguish overall peak demand hours from individual city peak hours. '
                           'Distinguish total pickup volume from delayed pickup volume, delay '
                           'percentages and courier workload.',
                           'daily_demand_analysis': 'Distinguish calendar dates from weekdays. Distinguish highest daily '
                           'pickup volume from highest daily delay volume or delay percentage.',
                           'operational_bottlenecks': 'Distinguish highest delayed pickup volume from highest delay '
                           'percentage and longest average delay. For city-hour hotspot '
                           'questions, select the corresponding city, hour and delay metric. '
                           'Preserve the minimum pickup group threshold.',
                           'capacity_planning': 'Distinguish capacity shortage group counts from shortage courier-days and '
                           'net capacity gaps. Preserve the assumed productivity target. Capacity '
                           'requirements are modeled estimates, not confirmed staffing requirements.'}


def select_tool_llm(state: AgentState):

    # Retrieve the user's question
    question = state["question"]

    # Let the LLM select the appropriate query
    selected_query = select_analytics_query(question)

    # Update the agent state
    return {
        "selected_tool": selected_query
    }


def select_analytics_query(question: str) -> str:

    if not isinstance(question, str) or not question.strip():
        return "unknown"

    normalized = question.lower().strip()

    normalized = re.sub(r"[-–—]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)

    # Improved courier productivity description

    QUERY_DESCRIPTIONS["courier_productivity"] = (
        "Analyze individual and city-level courier productivity, "
        "courier workload, delivery efficiency, average deliveries "
        "per active courier-day, and deliveries per courier per day."
    )

    # Deterministic routing for equivalent productivity expressions

    productivity_patterns = [
        r"\bdeliver(?:y|ies)\s+per\s+(?:active\s+)?courier\s+(?:per\s+)?day\b",
        r"\bdeliver(?:y|ies)\s+per\s+(?:active\s+)?courier\b",
        r"\bcourier\s+productivity\b",
        r"\bcourier\s+efficiency\b",
    ]

    # Avoid overriding potentially conflicting analytical requests

    conflicting_patterns = [
        r"\bforecast\b",
        r"\bpredict\b",
        r"\btomorrow\b",
        r"\bnext\s+(?:day|week|month|year)\b",
        r"\bcapacity\b",
        r"\bpickups?\b",
        r"\brevenue\b",
        r"\bprofit\b",
    ]

    productivity_match = any(
        re.search(pattern, normalized)
        for pattern in productivity_patterns
    )

    conflicting_match = any(
        re.search(pattern, normalized)
        for pattern in conflicting_patterns
    )

    if productivity_match and not conflicting_match:
        if "courier_productivity" in sql_queries:
            return "courier_productivity"

    # LLM-based routing for other questions

    query_options = "\n".join(
        f"{name}: {description}"
        for name, description in QUERY_DESCRIPTIONS.items()
    )

    prompt = f"""
You are a supply chain analytics query selector.

Available analytics queries:
{query_options}

User question:
{question}

Select the single most appropriate query.

Routing guidance:
- Deliveries per courier per day refers to courier productivity.
- Deliveries per active courier-day refers to courier productivity.
- City-level courier efficiency refers to courier productivity.
- Courier productivity includes individual and city-level analysis.
- Pickup staffing requirements and shortages refer to capacity planning.
- The available tools analyze historical data, not future forecasts.

Return only the exact query name.
Do not provide explanations.
If no query is relevant, return unknown.
"""

    response = llm.invoke(prompt)

    selected_query = str(response.content).strip().lower()

    if selected_query not in sql_queries:
        return "unknown"

    return selected_query


def execute_analytics_query(query_name: str) -> pd.DataFrame:

    # Validate the selected query
    if query_name not in sql_queries:
        raise ValueError(
            f"Unsupported analytics query: {query_name}"
        )

    # Retrieve the predefined SQL query
    query = sql_queries[query_name]

    # Execute using the AWS connector
    df = run_athena_query(query)

    return df


def validate_delivery_performance(df: pd.DataFrame) -> dict:

    df = df.copy()

    # Convert numerical columns to numeric data types
    numeric_columns = [
        "total_deliveries",
        "total_couriers",
        "avg_delivery_mins",
        "median_delivery_mins",
        "anomalous_records",
        "anomaly_pct"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

    # Validate required data
    if df.empty or df[numeric_columns].isna().any().any():
        raise ValueError("Missing delivery performance data")

    # Identify fastest city
    fastest = df.sort_values(
        "avg_delivery_mins", ascending=True
    ).iloc[0]

    # Identify slowest city
    slowest = df.sort_values(
        "avg_delivery_mins", ascending=False
    ).iloc[0]

    # Identify city with highest anomaly rate
    highest_anomaly = df.sort_values(
        "anomaly_pct", ascending=False
    ).iloc[0]

    # Create validated business facts
    return {
        "fastest_city": fastest["city_name"],
        "fastest_avg_delivery_mins": float(
            fastest["avg_delivery_mins"]
        ),
        "slowest_city": slowest["city_name"],
        "slowest_avg_delivery_mins": float(
            slowest["avg_delivery_mins"]
        ),
        "highest_anomaly_city": highest_anomaly["city_name"],
        "highest_anomaly_pct": float(
            highest_anomaly["anomaly_pct"]
        ),
        "total_deliveries": int(df["total_deliveries"].sum())
    }


def validate_pickup_performance(df: pd.DataFrame) -> dict:

    df = df.copy()

    numeric_columns = [
        "total_pickups",
        "total_couriers",
        "avg_pickup_mins",
        "delayed_pickups",
        "on_time_pickups",
        "on_time_pct",
        "delay_pct",
        "anomalous_records"
    ]

    # Convert Athena results into numeric values
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    # Validate data quality
    if df.empty or df[numeric_columns].isna().any().any():
        raise ValueError("Missing pickup performance data")

    # Identify best-performing city
    best_city = df.sort_values(
        "on_time_pct",
        ascending=False
    ).iloc[0]

    # Identify lowest-performing city
    worst_city = df.sort_values(
        "on_time_pct",
        ascending=True
    ).iloc[0]

    # Identify highest delay rate
    highest_delay = df.sort_values(
        "delay_pct",
        ascending=False
    ).iloc[0]

    # Identify slowest pickup city
    slowest_city = df.sort_values(
        "avg_pickup_mins",
        ascending=False
    ).iloc[0]

    # Calculate overall metrics
    total_pickups = int(df["total_pickups"].sum())
    total_delayed = int(df["delayed_pickups"].sum())
    total_on_time = int(df["on_time_pickups"].sum())

    if total_pickups <= 0:
        raise ValueError("Total pickups must be positive")

    overall_on_time_pct = round(
        total_on_time / total_pickups * 100,
        2
    )

    return {
        "best_on_time_city": best_city["city_name"],
        "best_on_time_pct": float(best_city["on_time_pct"]),

        "worst_on_time_city": worst_city["city_name"],
        "worst_on_time_pct": float(worst_city["on_time_pct"]),

        "highest_delay_city": highest_delay["city_name"],
        "highest_delay_pct": float(highest_delay["delay_pct"]),

        "slowest_pickup_city": slowest_city["city_name"],
        "slowest_avg_pickup_mins": float(
            slowest_city["avg_pickup_mins"]
        ),

        "total_pickups": total_pickups,
        "total_delayed_pickups": total_delayed,
        "total_on_time_pickups": total_on_time,
        "overall_on_time_pct": overall_on_time_pct
    }


def validate_pickup_risk(df: pd.DataFrame) -> dict:

    df = df.copy()

    numeric_columns = [
        "total_pickups",
        "delayed_pickups",
        "avg_delay_mins",
        "max_delay_mins",
        "category_pct"
    ]

    # Convert numeric columns
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    # Validate data quality
    if df.empty or df.isna().any().any():
        raise ValueError("Missing pickup risk data")

    if df.duplicated(
        subset=["city_name", "risk_category"]
    ).any():
        raise ValueError("Duplicate city-risk combinations")

    # Calculate total pickups and delays
    total_pickups = int(df["total_pickups"].sum())
    total_delayed = int(df["delayed_pickups"].sum())

    if total_pickups <= 0:
        raise ValueError("Total pickups must be positive")

    # Aggregate pickups by risk category
    risk_summary = (
        df.groupby("risk_category")["total_pickups"]
        .sum()
        .to_dict()
    )

    risk_summary = {
        str(category): int(count)
        for category, count in risk_summary.items()
    }

    # Filter critical-risk records
    critical_risk = df[
        df["risk_category"] == "Critical Risk"
    ]

    if critical_risk.empty:
        raise ValueError("Critical risk data unavailable")

    # City with highest critical-risk volume
    highest_critical_volume = critical_risk.sort_values(
        "total_pickups",
        ascending=False
    ).iloc[0]

    # City with highest critical-risk percentage
    highest_critical_pct = critical_risk.sort_values(
        "category_pct",
        ascending=False
    ).iloc[0]

    # City with highest average critical-risk delay
    highest_avg_delay = critical_risk.sort_values(
        "avg_delay_mins",
        ascending=False
    ).iloc[0]

    # City with maximum recorded delay
    maximum_delay = df.sort_values(
        "max_delay_mins",
        ascending=False
    ).iloc[0]

    total_critical = int(
        critical_risk["total_pickups"].sum()
    )

    return {
        "total_pickups": total_pickups,

        "total_delayed_pickups": total_delayed,

        "overall_delay_pct": round(
            total_delayed / total_pickups * 100, 2
        ),

        "risk_category_distribution": risk_summary,

        "total_critical_risk_pickups": total_critical,

        "overall_critical_risk_pct": round(
            total_critical / total_pickups * 100, 2
        ),

        "highest_critical_risk_volume_city":
            highest_critical_volume["city_name"],

        "highest_critical_risk_volume":
            int(highest_critical_volume["total_pickups"]),

        "highest_critical_risk_rate_city":
            highest_critical_pct["city_name"],

        "highest_critical_risk_rate_pct":
            float(highest_critical_pct["category_pct"]),

        "highest_avg_critical_delay_city":
            highest_avg_delay["city_name"],

        "highest_avg_critical_delay_mins":
            float(highest_avg_delay["avg_delay_mins"]),

        "maximum_recorded_delay_city":
            maximum_delay["city_name"],

        "maximum_recorded_delay_mins":
            float(maximum_delay["max_delay_mins"])
    }


def validate_courier_productivity(df: pd.DataFrame) -> dict:

    df = df.copy()

    numeric_columns = [
        "total_deliveries",
        "active_days",
        "deliveries_per_day",
        "avg_delivery_mins",
        "anomalous_records",
        "anomaly_pct"
    ]

    # Convert numeric columns
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    # Validate data quality
    if df.empty or df.isna().any().any():
        raise ValueError("Missing courier productivity data")

    if df.duplicated(
        subset=["city_name", "courier_id"]
    ).any():
        raise ValueError("Duplicate city-courier combinations")

    if (df["active_days"] <= 0).any():
        raise ValueError("Invalid active days")

    if (df["total_deliveries"] <= 0).any():
        raise ValueError("Invalid delivery counts")

    # Calculate overall metrics
    total_couriers = int(df["courier_id"].nunique())

    total_deliveries = int(df["total_deliveries"].sum())

    total_courier_days = int(df["active_days"].sum())

    total_anomalies = int(df["anomalous_records"].sum())

    # Calculate weighted overall productivity
    overall_productivity = round(
        total_deliveries / total_courier_days,
        2
    )

    # Rank couriers by daily delivery volume
    ranked_couriers = df.sort_values(
        "deliveries_per_day",
        ascending=False
    )

    highest_productivity = ranked_couriers.iloc[0]

    lowest_productivity = ranked_couriers.iloc[-1]

    # Calculate city-level productivity
    city_summary = (
        df.groupby("city_name")
        .agg(
            total_couriers=("courier_id", "nunique"),
            total_deliveries=("total_deliveries", "sum"),
            total_courier_days=("active_days", "sum")
        )
        .reset_index()
    )

    city_summary["deliveries_per_courier_day"] = (
        city_summary["total_deliveries"]
        / city_summary["total_courier_days"]
    ).round(2)

    city_summary = city_summary.sort_values(
        "deliveries_per_courier_day",
        ascending=False
    )

    # Identify highest and lowest productivity cities
    best_city = city_summary.iloc[0]

    lowest_city = city_summary.iloc[-1]

    # Extract top five courier records
    top_couriers = ranked_couriers[
        [
            "courier_id",
            "city_name",
            "total_deliveries",
            "active_days",
            "deliveries_per_day",
            "avg_delivery_mins",
            "anomaly_pct"
        ]
    ].head(5)

    return {
        "total_couriers": total_couriers,

        "total_deliveries": total_deliveries,

        "total_courier_active_days": total_courier_days,

        "overall_deliveries_per_courier_day":
            overall_productivity,

        "median_courier_deliveries_per_day":
            round(float(df["deliveries_per_day"].median()), 2),

        "total_anomalous_records": total_anomalies,

        "overall_anomaly_pct": round(
            total_anomalies / total_deliveries * 100, 2
                ),

        "highest_productivity_courier":
            str(highest_productivity["courier_id"]),

        "highest_productivity_courier_city":
            highest_productivity["city_name"],

        "highest_deliveries_per_day":
            float(highest_productivity["deliveries_per_day"]),

        "lowest_productivity_courier":
            str(lowest_productivity["courier_id"]),

        "lowest_deliveries_per_day":
            float(lowest_productivity["deliveries_per_day"]),

        "highest_productivity_city":
            best_city["city_name"],

        "highest_city_deliveries_per_courier_day":
            float(best_city["deliveries_per_courier_day"]),

        "lowest_productivity_city":
            lowest_city["city_name"],

        "lowest_city_deliveries_per_courier_day":
            float(lowest_city["deliveries_per_courier_day"]),

        "city_productivity_summary":
            city_summary.to_dict(orient="records"),

        "top_5_couriers":
            top_couriers.to_dict(orient="records")
    }


def validate_hourly_demand(df: pd.DataFrame) -> dict:

    df = df.copy()

    numeric_columns = [
        "hour_of_day",
        "total_pickups",
        "total_couriers",
        "avg_pickup_mins",
        "delayed_pickups",
        "delay_pct",
        "pickups_per_courier"
    ]

    # Convert numeric columns
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    # Validate data quality
    if df.empty or df.isna().any().any():
        raise ValueError("Missing hourly demand data")

    if df.duplicated(
        subset=["city_name", "hour_of_day"]
    ).any():
        raise ValueError("Duplicate city-hour combinations")

    if not df["hour_of_day"].between(0, 23).all():
        raise ValueError("Invalid hour of day")

    if (df["total_pickups"] <= 0).any():
        raise ValueError("Invalid pickup counts")

    if (df["total_couriers"] <= 0).any():
        raise ValueError("Invalid courier counts")

    if (
        (df["delayed_pickups"] < 0)
        | (df["delayed_pickups"] > df["total_pickups"])
    ).any():
        raise ValueError("Invalid delayed pickup counts")

    # Calculate overall metrics
    total_pickups = int(df["total_pickups"].sum())

    total_delayed = int(df["delayed_pickups"].sum())

    # Aggregate demand across cities by hour
    hourly_summary = (
        df.groupby("hour_of_day")
        .agg(
            total_pickups=("total_pickups", "sum"),
            delayed_pickups=("delayed_pickups", "sum")
        )
        .reset_index()
    )

    hourly_summary["delay_pct"] = (
        hourly_summary["delayed_pickups"]
        / hourly_summary["total_pickups"] * 100
    ).round(2)

    # Identify overall peak demand hour
    peak_hour = hourly_summary.sort_values(
        "total_pickups",
        ascending=False
    ).iloc[0]

    # Identify lowest observed demand hour
    lowest_hour = hourly_summary.sort_values(
        "total_pickups",
        ascending=True
    ).iloc[0]

    # Identify hour with most delayed pickups
    highest_delay_hour = hourly_summary.sort_values(
        "delayed_pickups",
        ascending=False
    ).iloc[0]

    # Identify city-hour with highest demand
    peak_city_hour = df.sort_values(
        "total_pickups",
        ascending=False
    ).iloc[0]

    # Identify highest workload pressure
    highest_workload = df.sort_values(
        "pickups_per_courier",
        ascending=False
    ).iloc[0]

    # Identify highest delay rate
    highest_delay_rate = df.sort_values(
        "delay_pct",
        ascending=False
    ).iloc[0]

    # Identify peak demand hour for each city
    city_peak_hours = (
        df.sort_values(
            "total_pickups",
            ascending=False
        )
        .drop_duplicates(subset=["city_name"])
        [
            [
                "city_name",
                "hour_of_day",
                "total_pickups",
                "total_couriers",
                "delay_pct",
                "pickups_per_courier"
            ]
        ]
    )

    # Extract top five demand hours
    top_hours = hourly_summary.sort_values(
        "total_pickups",
        ascending=False
    ).head(5)

    return {
        "total_pickups": total_pickups,

        "total_delayed_pickups": total_delayed,

        "overall_delay_pct": round(
            total_delayed / total_pickups * 100, 2
        ),

        "overall_peak_demand_hour":
            int(peak_hour["hour_of_day"]),

        "overall_peak_hour_pickups":
            int(peak_hour["total_pickups"]),

        "lowest_observed_demand_hour":
            int(lowest_hour["hour_of_day"]),

        "lowest_observed_hour_pickups":
            int(lowest_hour["total_pickups"]),

        "highest_delay_volume_hour":
            int(highest_delay_hour["hour_of_day"]),

        "highest_hourly_delayed_pickups":
            int(highest_delay_hour["delayed_pickups"]),

        "highest_demand_city":
            peak_city_hour["city_name"],

        "highest_demand_city_hour":
            int(peak_city_hour["hour_of_day"]),

        "highest_city_hour_pickups":
            int(peak_city_hour["total_pickups"]),

        "highest_workload_city":
            highest_workload["city_name"],

        "highest_workload_hour":
            int(highest_workload["hour_of_day"]),

        "highest_pickups_per_courier":
            float(highest_workload["pickups_per_courier"]),

        "highest_delay_rate_city":
            highest_delay_rate["city_name"],

        "highest_delay_rate_hour":
            int(highest_delay_rate["hour_of_day"]),

        "highest_city_hour_delay_pct":
            float(highest_delay_rate["delay_pct"]),

        "highest_delay_rate_pickup_count":
            int(highest_delay_rate["total_pickups"]),

        "city_peak_demand_hours":
            city_peak_hours.to_dict(orient="records"),

        "top_5_demand_hours":
            top_hours.to_dict(orient="records")
    }


def validate_daily_demand(df: pd.DataFrame) -> dict:

    df = df.copy()

    numeric_columns = [
        "total_pickups",
        "active_couriers",
        "delayed_pickups",
        "avg_pickup_mins",
        "delay_pct",
        "pickups_per_courier"
    ]

    # Convert numeric columns
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    # Convert activity date
    df["activity_date"] = pd.to_datetime(
        df["activity_date"],
        errors="raise"
    )

    # Validate data quality
    if df.empty or df.isna().any().any():
        raise ValueError("Missing daily demand data")

    if df.duplicated(
        subset=["city_name", "activity_date"]
    ).any():
        raise ValueError("Duplicate city-date combinations")

    if (df["total_pickups"] <= 0).any():
        raise ValueError("Invalid pickup counts")

    if (df["active_couriers"] <= 0).any():
        raise ValueError("Invalid active courier counts")

    if (
        (df["delayed_pickups"] < 0)
        | (df["delayed_pickups"] > df["total_pickups"])
    ).any():
        raise ValueError("Invalid delayed pickup counts")

    # Verify weekday labels
    if not (
        df["activity_date"].dt.day_name()
        == df["pickup_day"]
    ).all():
        raise ValueError("Inconsistent weekday labels")

    # Calculate overall metrics
    total_pickups = int(df["total_pickups"].sum())

    total_delayed = int(df["delayed_pickups"].sum())

    total_days = int(df["activity_date"].nunique())

    # Aggregate demand across cities by date
    daily_summary = (
        df.groupby("activity_date")
        .agg(
            total_pickups=("total_pickups", "sum"),
            delayed_pickups=("delayed_pickups", "sum"),
            total_courier_days=("active_couriers", "sum")
        )
        .reset_index()
    )

    daily_summary["delay_pct"] = (
        daily_summary["delayed_pickups"]
        / daily_summary["total_pickups"] * 100
    ).round(2)

    daily_summary["pickups_per_courier_day"] = (
        daily_summary["total_pickups"]
        / daily_summary["total_courier_days"]
    ).round(2)

    # Identify peak demand date
    peak_date = daily_summary.sort_values(
        "total_pickups",
        ascending=False
    ).iloc[0]

    # Identify lowest observed demand date
    lowest_date = daily_summary.sort_values(
        "total_pickups"
    ).iloc[0]

    # Identify date with most delayed pickups
    highest_delay_date = daily_summary.sort_values(
        "delayed_pickups",
        ascending=False
    ).iloc[0]

    # Identify highest daily delay rate
    highest_delay_rate = daily_summary.sort_values(
        "delay_pct",
        ascending=False
    ).iloc[0]

    # Identify highest city-day workload
    highest_workload = df.sort_values(
        "pickups_per_courier",
        ascending=False
    ).iloc[0]

    # Calculate weekday demand patterns
    daily_summary["weekday"] = (
        daily_summary["activity_date"].dt.day_name()
    )

    weekday_summary = (
        daily_summary.groupby("weekday")
        .agg(
            observed_days=("activity_date", "nunique"),
            total_pickups=("total_pickups", "sum"),
            delayed_pickups=("delayed_pickups", "sum")
        )
        .reset_index()
    )

    weekday_summary["avg_daily_pickups"] = (
        weekday_summary["total_pickups"]
        / weekday_summary["observed_days"]
    ).round(2)

    weekday_summary["delay_pct"] = (
        weekday_summary["delayed_pickups"]
        / weekday_summary["total_pickups"] * 100
    ).round(2)

    weekday_summary = weekday_summary.sort_values(
        "avg_daily_pickups",
        ascending=False
    )

    busiest_weekday = weekday_summary.iloc[0]

    # Identify peak demand date for each city
    city_peak_dates = (
        df.sort_values(
            "total_pickups",
            ascending=False
        )
        .drop_duplicates(subset=["city_name"])
        [
            [
                "city_name",
                "activity_date",
                "total_pickups",
                "active_couriers",
                "delay_pct",
                "pickups_per_courier"
            ]
        ]
        .copy()
    )

    # Extract top five demand dates
    top_dates = daily_summary.sort_values(
        "total_pickups",
        ascending=False
    ).head(5).copy()

    # Convert dates to strings for JSON serialization
    city_peak_dates["activity_date"] = (
        city_peak_dates["activity_date"]
        .dt.strftime("%Y-%m-%d")
    )

    top_dates["activity_date"] = (
        top_dates["activity_date"]
        .dt.strftime("%Y-%m-%d")
    )

    return {
        "total_pickups": total_pickups,

        "total_delayed_pickups": total_delayed,

        "overall_delay_pct": round(
            total_delayed / total_pickups * 100, 2
        ),

        "total_observed_days": total_days,

        "average_daily_pickups": round(
            total_pickups / total_days, 2
        ),

        "peak_demand_date":
            str(peak_date["activity_date"].date()),

        "peak_daily_pickups":
            int(peak_date["total_pickups"]),

        "lowest_observed_demand_date":
            str(lowest_date["activity_date"].date()),

        "lowest_daily_pickups":
            int(lowest_date["total_pickups"]),

        "highest_delay_volume_date":
            str(highest_delay_date["activity_date"].date()),

        "highest_daily_delayed_pickups":
            int(highest_delay_date["delayed_pickups"]),

        "highest_delay_rate_date":
            str(highest_delay_rate["activity_date"].date()),

        "highest_daily_delay_pct":
            float(highest_delay_rate["delay_pct"]),

        "highest_delay_rate_date_pickups":
            int(highest_delay_rate["total_pickups"]),

        "highest_workload_city":
            highest_workload["city_name"],

        "highest_workload_date":
            str(highest_workload["activity_date"].date()),

        "highest_daily_pickups_per_courier":
            float(highest_workload["pickups_per_courier"]),

        "busiest_weekday":
            busiest_weekday["weekday"],

        "busiest_weekday_avg_pickups":
            float(busiest_weekday["avg_daily_pickups"]),

        "weekday_demand_summary":
            weekday_summary.to_dict(orient="records"),

        "city_peak_demand_dates":
            city_peak_dates.to_dict(orient="records"),

        "top_5_demand_dates":
            top_dates.to_dict(orient="records")
    }


def validate_operational_bottlenecks(df: pd.DataFrame) -> dict:

    df = df.copy()

    numeric_columns = [
        "hour_of_day",
        "total_pickups",
        "total_couriers",
        "delayed_pickups",
        "delay_pct",
        "avg_late_pickup_mins",
        "critical_risk_pickups"
    ]

    # Convert numeric columns
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    # Validate data quality
    required_columns = [
        column for column in df.columns
        if column != "avg_late_pickup_mins"
    ]

    if df.empty or df[required_columns].isna().any().any():
        raise ValueError("Missing operational bottleneck data")

    if df.duplicated(
        subset=["city_name", "hour_of_day"]
    ).any():
        raise ValueError("Duplicate city-hour combinations")

    if not df["hour_of_day"].between(0, 23).all():
        raise ValueError("Invalid hour of day")

    if (df["total_pickups"] < 100).any():
        raise ValueError("Minimum pickup threshold violated")

    if (df["total_couriers"] <= 0).any():
        raise ValueError("Invalid courier counts")

    if (
        (df["delayed_pickups"] < 0)
        | (df["delayed_pickups"] > df["total_pickups"])
    ).any():
        raise ValueError("Invalid delayed pickup counts")

    if (
        (df["critical_risk_pickups"] < 0)
        | (
            df["critical_risk_pickups"]
            > df["delayed_pickups"]
        )
    ).any():
        raise ValueError("Invalid critical-risk counts")

    # Validate legitimate missing average delay values
    missing_delay = df["avg_late_pickup_mins"].isna()

    if (
        missing_delay & (df["delayed_pickups"] > 0)
    ).any():
        raise ValueError("Unexpected missing average delay")

    if (
        ~missing_delay & (df["delayed_pickups"] == 0)
    ).any():
        raise ValueError("Invalid average delay for zero delays")

    # Calculate overall eligible metrics
    total_pickups = int(df["total_pickups"].sum())

    total_delayed = int(df["delayed_pickups"].sum())

    total_critical = int(
        df["critical_risk_pickups"].sum()
    )

    # Identify highest delay volume
    highest_delay_volume = df.sort_values(
        "delayed_pickups",
        ascending=False
    ).iloc[0]

    # Identify highest delay percentage
    highest_delay_rate = df.sort_values(
        "delay_pct",
        ascending=False
    ).iloc[0]

    # Identify highest average delay severity
    delayed_groups = df[
        df["delayed_pickups"] > 0
    ].copy()

    if delayed_groups.empty:
        raise ValueError("No delayed pickups available for ranking")

    highest_delay_severity = delayed_groups.sort_values(
        "avg_late_pickup_mins",
        ascending=False
    ).iloc[0]

    # Identify highest critical-risk volume
    highest_critical_risk = df.sort_values(
        "critical_risk_pickups",
        ascending=False
    ).iloc[0]

    # Calculate city-level bottleneck metrics
    city_summary = (
        df.groupby("city_name")
        .agg(
            total_pickups=("total_pickups", "sum"),
            delayed_pickups=("delayed_pickups", "sum"),
            critical_risk_pickups=(
                "critical_risk_pickups", "sum"
            )
        )
        .reset_index()
    )

    city_summary["delay_pct"] = (
        city_summary["delayed_pickups"]
        / city_summary["total_pickups"] * 100
    ).round(2)

    city_summary = city_summary.sort_values(
        "delayed_pickups",
        ascending=False
    )

    # Calculate weighted average late pickup duration
    weighted_avg_delay = round(
        float(
            (
                delayed_groups["avg_late_pickup_mins"]
                * delayed_groups["delayed_pickups"]
            ).sum()
            / total_delayed
        ),
        2
    )

    # Extract top five bottlenecks by delay volume
    top_bottlenecks = df.sort_values(
        "delayed_pickups",
        ascending=False
    ).head(5)

    return {
        "minimum_pickups_per_group": 100,

        "total_city_hour_groups": len(df),

        "total_eligible_pickups": total_pickups,

        "total_eligible_delayed_pickups": total_delayed,

        "eligible_delay_pct": round(
            total_delayed / total_pickups * 100, 2
        ),

        "total_eligible_critical_risk_pickups":
            total_critical,

        "eligible_critical_risk_pct": round(
            total_critical / total_pickups * 100, 2
        ),

        "weighted_avg_late_pickup_mins":
            weighted_avg_delay,

        "zero_delay_groups":
            int((df["delayed_pickups"] == 0).sum()),

        "highest_delay_volume_city":
            highest_delay_volume["city_name"],

        "highest_delay_volume_hour":
            int(highest_delay_volume["hour_of_day"]),

        "highest_city_hour_delayed_pickups":
            int(highest_delay_volume["delayed_pickups"]),

        "highest_delay_rate_city":
            highest_delay_rate["city_name"],

        "highest_delay_rate_hour":
            int(highest_delay_rate["hour_of_day"]),

        "highest_city_hour_delay_pct":
            float(highest_delay_rate["delay_pct"]),

        "highest_delay_rate_pickup_count":
            int(highest_delay_rate["total_pickups"]),

        "highest_delay_severity_city":
            highest_delay_severity["city_name"],

        "highest_delay_severity_hour":
            int(highest_delay_severity["hour_of_day"]),

        "highest_avg_late_pickup_mins":
            float(
                highest_delay_severity["avg_late_pickup_mins"]
        ),

        "highest_delay_severity_delayed_pickups":
            int(highest_delay_severity["delayed_pickups"]),

        "highest_critical_risk_city":
            highest_critical_risk["city_name"],

        "highest_critical_risk_hour":
            int(highest_critical_risk["hour_of_day"]),

        "highest_city_hour_critical_risk_pickups":
            int(highest_critical_risk["critical_risk_pickups"]),

        "city_bottleneck_summary":
            city_summary.to_dict(orient="records"),

        "top_5_bottlenecks":
            top_bottlenecks.astype(object).where(
                top_bottlenecks.notna(), None
        ).to_dict(orient="records")
    }


def validate_capacity_planning(df: pd.DataFrame) -> dict:

    df = df.copy()

    PRODUCTIVITY_TARGET = 10

    numeric_columns = [
        "total_pickups",
        "active_couriers",
        "required_couriers",
        "actual_productivity",
        "capacity_gap",
        "delayed_pickups",
        "delay_pct"
    ]

    # Convert numeric columns
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    # Convert activity date
    df["activity_date"] = pd.to_datetime(
        df["activity_date"],
        errors="raise"
    )

    # Validate data quality
    if df.empty or df.isna().any().any():
        raise ValueError("Missing capacity planning data")

    if df.duplicated(
        subset=["city_name", "activity_date"]
    ).any():
        raise ValueError("Duplicate city-date combinations")

    if (df["total_pickups"] <= 0).any():
        raise ValueError("Invalid pickup counts")

    if (df["active_couriers"] <= 0).any():
        raise ValueError("Invalid active courier counts")

    if (
        (df["delayed_pickups"] < 0)
        | (df["delayed_pickups"] > df["total_pickups"])
    ).any():
        raise ValueError("Invalid delayed pickup counts")

    # Independently verify required couriers
    expected_required = np.ceil(
        df["total_pickups"] / PRODUCTIVITY_TARGET
    ).astype(int)

    if not (
        df["required_couriers"] == expected_required
    ).all():
        raise ValueError("Incorrect required courier calculation")

    # Independently verify capacity gap
    expected_gap = (
        df["required_couriers"]
        - df["active_couriers"]
    )

    if not (
        df["capacity_gap"] == expected_gap
    ).all():
        raise ValueError("Incorrect capacity gap calculation")

    # Verify capacity classification
    expected_status = np.select(
        [
            df["capacity_gap"] > 0,
            df["capacity_gap"] < 0
        ],
        [
            "Capacity Shortage",
            "Surplus Capacity"
        ],
        default="Balanced Capacity"
    )

    if not (
        df["capacity_status"] == expected_status
    ).all():
        raise ValueError("Incorrect capacity classification")

    # Verify actual productivity
    expected_productivity = (
        df["total_pickups"]
        / df["active_couriers"]
    )

    if not np.allclose(
        df["actual_productivity"],
        expected_productivity,
        atol=0.005001,
        rtol=0
    ):
        raise ValueError("Incorrect productivity calculation")

    # Verify delay percentage
    expected_delay_pct = (
        df["delayed_pickups"]
        / df["total_pickups"] * 100
    )

    if not np.allclose(
        df["delay_pct"],
        expected_delay_pct,
        atol=0.005001,
        rtol=0
    ):
        raise ValueError("Incorrect delay percentage")

    # Calculate overall metrics
    total_pickups = int(df["total_pickups"].sum())

    total_delayed = int(df["delayed_pickups"].sum())

    total_active = int(df["active_couriers"].sum())

    total_required = int(df["required_couriers"].sum())

    # Separate shortages and surpluses
    shortage_df = df[df["capacity_gap"] > 0].copy()

    surplus_df = df[df["capacity_gap"] < 0].copy()

    balanced_df = df[df["capacity_gap"] == 0].copy()

    total_shortage = int(
        shortage_df["capacity_gap"].sum()
    )

    total_surplus = int(
        -surplus_df["capacity_gap"].sum()
    )

    # Create shortage and surplus columns
    df["shortage_courier_days"] = (
        df["capacity_gap"].clip(lower=0)
    )

    df["surplus_courier_days"] = (
        -df["capacity_gap"].clip(upper=0)
    )

    df["is_shortage"] = (
        df["capacity_gap"] > 0
    ).astype(int)

    df["is_surplus"] = (
        df["capacity_gap"] < 0
    ).astype(int)

    # Calculate city-level capacity metrics
    city_summary = (
        df.groupby("city_name")
        .agg(
            total_pickups=("total_pickups", "sum"),
            active_courier_days=("active_couriers", "sum"),
            required_courier_days=("required_couriers", "sum"),
            shortage_courier_days=(
                "shortage_courier_days", "sum"
            ),
            surplus_courier_days=(
                "surplus_courier_days", "sum"
            ),
            shortage_days=("is_shortage", "sum"),
            surplus_days=("is_surplus", "sum"),
            delayed_pickups=("delayed_pickups", "sum")
        )
        .reset_index()
    )

    city_summary["net_capacity_gap"] = (
        city_summary["required_courier_days"]
        - city_summary["active_courier_days"]
    )

    city_summary["actual_productivity"] = (
        city_summary["total_pickups"]
        / city_summary["active_courier_days"]
    ).round(2)

    city_summary["delay_pct"] = (
        city_summary["delayed_pickups"]
        / city_summary["total_pickups"] * 100
    ).round(2)

    city_summary = city_summary.sort_values(
        "shortage_courier_days",
        ascending=False
    )

    # Identify largest individual shortage
    largest_shortage = None

    if not shortage_df.empty:

        row = shortage_df.sort_values(
            "capacity_gap",
            ascending=False
        ).iloc[0]

        largest_shortage = {
            "city_name": row["city_name"],
            "activity_date": str(row["activity_date"].date()),
            "total_pickups": int(row["total_pickups"]),
            "active_couriers": int(row["active_couriers"]),
            "required_couriers": int(row["required_couriers"]),
            "capacity_gap": int(row["capacity_gap"]),
            "delay_pct": float(row["delay_pct"])
        }

    # Identify largest individual surplus
    largest_surplus = None

    if not surplus_df.empty:

        row = surplus_df.sort_values(
            "capacity_gap",
            ascending=True
        ).iloc[0]

        largest_surplus = {
            "city_name": row["city_name"],
            "activity_date": str(row["activity_date"].date()),
            "surplus_couriers": int(-row["capacity_gap"])
        }

    # Identify top five shortage groups
    top_shortages = shortage_df.sort_values(
        "capacity_gap",
        ascending=False
    ).head(5).copy()

    top_shortages["activity_date"] = (
        top_shortages["activity_date"]
        .dt.strftime("%Y-%m-%d")
    )

    return {
        "assumed_pickups_per_courier_day":
            PRODUCTIVITY_TARGET,

        "total_city_day_groups":
            len(df),

        "total_observed_days":
            int(df["activity_date"].nunique()),

        "total_pickups":
            total_pickups,

        "total_delayed_pickups":
            total_delayed,

        "overall_delay_pct":
            round(total_delayed / total_pickups * 100, 2),

        "total_active_courier_days":
            total_active,

        "total_required_courier_days":
            total_required,

        "overall_actual_productivity":
            round(total_pickups / total_active, 2),

        "net_capacity_gap":
            total_required - total_active,

        "total_shortage_courier_days":
            total_shortage,

        "total_surplus_courier_days":
            total_surplus,

        "capacity_shortage_groups":
            len(shortage_df),

        "surplus_capacity_groups":
            len(surplus_df),

        "balanced_capacity_groups":
            len(balanced_df),

        "shortage_group_pct":
            round(len(shortage_df) / len(df) * 100, 2),

        "largest_individual_shortage":
            largest_shortage,

        "largest_individual_surplus":
            largest_surplus,

        "city_capacity_summary":
            city_summary.to_dict(orient="records"),

        "top_5_capacity_shortages":
            top_shortages.to_dict(orient="records")
    }


def resolve_fact_dependencies(
    tool_name: str,
    selected_keys: list[str],
    facts: dict
) -> list[str]:

    # Validate selected keys
    if not isinstance(selected_keys, list):
        raise ValueError("Selected fact keys must be a list")

    if not all(
        isinstance(key, str) for key in selected_keys
    ):
        raise ValueError("Fact keys must be strings")

    invalid_keys = [
        key for key in selected_keys
        if key not in facts
    ]

    if invalid_keys:
        raise ValueError(
            f"Invalid fact keys: {invalid_keys}"
        )

    # Remove duplicate keys while preserving order
    resolved_keys = list(dict.fromkeys(selected_keys))

    # Retrieve dependency groups for the selected tool
    dependency_groups = FACT_DEPENDENCY_REGISTRY.get(
        tool_name,
        []
    )

    # Resolve direct and indirect dependencies
    changed = True

    while changed:

        changed = False

        for group in dependency_groups:

            # Check whether any related fact was selected
            if any(
                key in resolved_keys for key in group
            ):

                for key in group:

                    if key not in facts:
                        raise ValueError(
                            f"Missing dependency fact: {key}"
                        )

                    if key not in resolved_keys:

                        resolved_keys.append(key)

                        changed = True

    return resolved_keys


def verify_structured_response(
    tool_name: str,
    structured_response: dict,
    facts: dict
) -> dict:

    # Verify analytics tool
    if tool_name not in VALIDATION_REGISTRY:
        raise ValueError(
            f"Unknown analytics tool: {tool_name}"
        )

    # Verify response structure
    if not isinstance(structured_response, dict):
        raise ValueError(
            "Structured response must be a dictionary"
        )

    required_fields = {
        "answerable",
        "selected_fact_keys"
    }

    if set(structured_response) != required_fields:
        raise ValueError(
            "Invalid structured response fields"
        )

    answerable = structured_response["answerable"]

    selected_keys = structured_response[
        "selected_fact_keys"
    ]

    # Verify answerable field
    if not isinstance(answerable, bool):
        raise ValueError(
            "Answerable field must be a boolean"
        )

    # Verify selected fact keys
    if not isinstance(selected_keys, list):
        raise ValueError(
            "Selected fact keys must be a list"
        )

    if not all(
        isinstance(key, str)
        for key in selected_keys
    ):
        raise ValueError(
            "All selected fact keys must be strings"
        )

    # Handle unanswerable questions
    if not answerable:

        if selected_keys:
            raise ValueError(
                "Unanswerable response contains selected facts"
            )

        return {
            "answerable": False,
            "verification_status": "PASSED",
            "original_fact_keys": [],
            "resolved_fact_keys": [],
            "automatically_added_keys": [],
            "verified_facts": {}
        }

    # Reject empty answerable responses
    if not selected_keys:
        raise ValueError(
            "Answerable response contains no selected facts"
        )

    # Reject invented fact references
    invalid_keys = [
        key for key in selected_keys
        if key not in facts
    ]

    if invalid_keys:
        raise ValueError(
            f"Invalid fact references: {invalid_keys}"
        )

    # Resolve missing supporting facts
    resolved_keys = resolve_fact_dependencies(
        tool_name=tool_name,
        selected_keys=selected_keys,
        facts=facts
    )

    # Include mandatory business context
    mandatory_context = {
        "capacity_planning": [
            "assumed_pickups_per_courier_day"
        ],
        "operational_bottlenecks": [
            "minimum_pickups_per_group"
        ]
    }

    for key in mandatory_context.get(tool_name, []):

        if key not in facts:
            raise ValueError(
                f"Missing mandatory business context: {key}"
            )

        if key not in resolved_keys:
            resolved_keys.append(key)

    # Resolve any dependencies of added context
    resolved_keys = resolve_fact_dependencies(
        tool_name,
        resolved_keys,
        facts
    )

    # Identify automatically added facts
    added_keys = [
        key for key in resolved_keys
        if key not in selected_keys
    ]

    # Retrieve actual deterministic business values
    verified_facts = {
        key: facts[key]
        for key in resolved_keys
    }

    # Verify JSON compatibility
    json.dumps(
        verified_facts,
        allow_nan=False
    )

    return {
        "answerable": True,
        "verification_status": "PASSED",
        "original_fact_keys": selected_keys.copy(),
        "resolved_fact_keys": resolved_keys,
        "automatically_added_keys": added_keys,
        "verified_facts": verified_facts
    }


def format_fact_label(key: str) -> str:

    label = key.replace("_", " ")

    label = label.replace("pct", "percentage")
    label = label.replace("mins", "minutes")
    label = label.replace("avg", "average")

    return label.capitalize()


def format_fact_value(key: str, value) -> str:

    if value is None:
        return "Not available"

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, (int, float)):

        if key.endswith("_pct"):
            return f"{value:,.2f}%"

        if key.endswith("_mins"):
            return f"{value:,.2f} minutes"

        if isinstance(value, int):
            return f"{value:,}"

        return f"{value:,.2f}"

    return str(value)


def format_business_response(
    tool_name: str,
    question: str,
    verified_response: dict
) -> str:

    # Require successful verification
    if verified_response.get("verification_status") != "PASSED":

        raise ValueError(
            "Cannot format an unverified response"
        )

    # Handle unanswerable questions
    if not verified_response["answerable"]:

        return (
            "The available business facts are insufficient "
            "to answer this question reliably."
        )

    facts = verified_response["verified_facts"]

    # Initialize response
    sections = [
        "## Business Analytics Response",
        "",
        f"**Question:** {question}",
        "",
        f"**Analytics tool:** {format_fact_label(tool_name)}",
        "",
        "### Verified Business Findings",
        ""
    ]

    # Format verified facts
    for key, value in facts.items():

        label = format_fact_label(key)

        # Handle nested dictionary
        if isinstance(value, dict):

            sections.append(f"**{label}:**")

            for nested_key, nested_value in value.items():

                sections.append(
                    f"- {format_fact_label(nested_key)}: "
                    f"{format_fact_value(nested_key, nested_value)}"
                )

            sections.append("")

        # Handle lists of records
        elif isinstance(value, list):

            sections.append(f"**{label}:**")

            if not value:

                sections.append("- No records available")

            else:

                for index, record in enumerate(value, start=1):

                    if isinstance(record, dict):

                        formatted_record = "; ".join(
                            f"{format_fact_label(k)}: "
                            f"{format_fact_value(k, v)}"
                            for k, v in record.items()
                        )

                        sections.append(
                            f"{index}. {formatted_record}"
                        )

                    else:

                        sections.append(
                            f"{index}. {format_fact_value(key, record)}"
                        )

            sections.append("")

        # Handle individual business facts
        else:

            sections.append(
                f"- **{label}:** "
                f"{format_fact_value(key, value)}"
            )

    # Add tool-specific analytical limitations
    if tool_name == "capacity_planning":

        target = facts["assumed_pickups_per_courier_day"]

        sections.extend([
            "",
            "### Planning Assumptions",
            "",
            f"- Assumed productivity target: "
            f"{target} pickups per courier-day.",
            "- Capacity shortages and surpluses are modeled estimates.",
            "- Accumulated capacity gaps represent courier-days, "
            "not unique employees."
        ])

    elif tool_name == "operational_bottlenecks":

        threshold = facts["minimum_pickups_per_group"]

        sections.extend([
            "",
            "### Analytical Scope",
            "",
            f"- Only city-hour groups with at least "
            f"{threshold} pickups are included.",
            "- Observed bottlenecks do not establish root causes.",
            "- Extreme delay averages may have small sample sizes."
        ])

    # Add general analytical context
    sections.extend([
        "",
        "### Data Reliability",
        "",
        "- Source: LaDe historical analytics.",
        "- Business values retrieved from deterministic validators.",
        "- Fact references and supporting dependencies verified.",
        "- Historical observations do not guarantee future outcomes."
    ])

    return "\n".join(sections)


def generate_guided_structured_response(
    question: str,
    tool_name: str,
    facts: dict
) -> dict:

    if tool_name not in FACT_SELECTION_GUIDANCE:
        raise ValueError(
            f"No fact-selection guidance for {tool_name}"
        )

    if not facts:
        raise ValueError("Validated business facts are missing")

    guidance = FACT_SELECTION_GUIDANCE[tool_name]

    available_keys = "\n".join(
        f"- {key}" for key in facts
    )

    prompt = f"""
You are a supply chain business analytics assistant.

Your task is to select relevant verified business fact keys
that directly answer the user's question.

ANALYTICS TOOL:
{tool_name}

USER QUESTION:
{question}

DOMAIN-SPECIFIC GUIDANCE:
{guidance}

AVAILABLE FACT KEYS:
{available_keys}

VALIDATED BUSINESS FACTS:
{json.dumps(facts, indent=2, allow_nan=False)}

STRICT INSTRUCTIONS:

1. Select only fact keys that directly answer the question.
2. Follow the domain-specific guidance.
3. Distinguish individual-level and aggregated metrics.
4. Include the relevant entity and its associated metric.
5. Never invent fact keys or numerical values.
6. Avoid unrelated facts and unnecessary summaries.
7. If the available facts cannot answer the question,
   set answerable to false and return an empty list.
8. Return only a valid JSON object.
9. Do not include explanations or Markdown formatting.

REQUIRED JSON FORMAT:

{{
    "answerable": true,
    "selected_fact_keys": [
        "existing_fact_key"
    ]
}}
"""

    response = llm.invoke(prompt)

    response_text = str(response.content).strip()

    # Handle optional Markdown JSON fences

    fenced_json = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        response_text,
        flags=re.DOTALL | re.IGNORECASE
    )

    if fenced_json:
        response_text = fenced_json.group(1)

    # Parse structured JSON response

    structured_response = json.loads(response_text)

    if not isinstance(structured_response, dict):
        raise ValueError(
            "Structured AI response must be a JSON object"
        )

    return structured_response


def final_select_tool(state: FinalAgentState) -> dict:

    try:

        question = state.get("question")

        if not question or not question.strip():
            raise ValueError("User question is missing")

        result = select_tool_llm({
            "question": question,
            "selected_tool": "",
            "response": ""
        })

        selected_tool = result["selected_tool"]

        if selected_tool not in sql_queries:
            selected_tool = "unknown"

        return {
            "selected_tool": selected_tool,
            "error": ""
        }

    except Exception as error:

        return {
            "selected_tool": "unknown",
            "error": f"Tool selection failed: {error}"
        }


def final_execute_tool(state: FinalAgentState) -> dict:

    try:

        tool_name = state.get("selected_tool")

        if not tool_name or tool_name not in sql_queries:
            raise ValueError("Invalid or missing analytics tool")

        df = execute_analytics_query(tool_name)

        if df.empty:
            raise ValueError("Athena returned no records")

        # Convert records into JSON-compatible Python data
        raw_data = json.loads(
            df.to_json(orient="records")
        )

        return {
            "raw_data": raw_data,
            "error": ""
        }

    except Exception as error:

        return {
            "error": f"SQL execution failed: {error}"
        }


def final_validate_data(state: FinalAgentState) -> dict:

    try:

        tool_name = state.get("selected_tool")

        if not tool_name or tool_name not in VALIDATION_REGISTRY:
            raise ValueError(
                f"No validator registered for {tool_name}"
            )

        raw_data = state.get("raw_data")

        if not raw_data:
            raise ValueError("Raw analytics data is missing")

        df = pd.DataFrame(raw_data)

        validator = VALIDATION_REGISTRY[tool_name]

        validated_facts = validator(df)

        # Ensure facts are JSON-compatible
        json.dumps(
            validated_facts,
            allow_nan=False
        )

        return {
            "validated_facts": validated_facts,
            "error": ""
        }

    except Exception as error:

        return {
            "error": f"Business validation failed: {error}"
        }


def final_select_facts_guided(
    state: FinalAgentState
) -> dict:

    try:

        question = state.get("question")
        tool_name = state.get("selected_tool")
        facts = state.get("validated_facts")

        if not question:
            raise ValueError("User question is missing")

        if not tool_name:
            raise ValueError("Analytics tool is missing")

        if not facts:
            raise ValueError("Validated business facts are missing")

        structured_response = (
            generate_guided_structured_response(
                question=question,
                tool_name=tool_name,
                facts=facts
            )
        )

        return {
            "structured_response": structured_response,
            "error": ""
        }

    except Exception as error:

        return {
            "error": (
                f"Guided fact selection failed: {error}"
            )
        }


def final_verify_response(state: FinalAgentState) -> dict:

    try:

        tool_name = state.get("selected_tool")
        facts = state.get("validated_facts")
        structured_response = state.get("structured_response")

        if not tool_name:
            raise ValueError("Analytics tool is missing")

        if not facts:
            raise ValueError("Validated business facts are missing")

        if structured_response is None:
            raise ValueError("Structured response is missing")

        verified_response = verify_structured_response(
            tool_name=tool_name,
            structured_response=structured_response,
            facts=facts
        )

        return {
            "verified_response": verified_response,
            "verification_status": "PASSED",
            "error": ""
        }

    except Exception as error:

        return {
            "verification_status": "FAILED",
            "error": f"Response verification failed: {error}"
        }


def final_format_response(state: FinalAgentState) -> dict:

    try:

        tool_name = state.get("selected_tool")
        question = state.get("question")
        verified_response = state.get("verified_response")

        if not tool_name:
            raise ValueError("Analytics tool is missing")

        if not question:
            raise ValueError("User question is missing")

        if not verified_response:
            raise ValueError("Verified response is missing")

        if state.get("verification_status") != "PASSED":
            raise ValueError("Response verification has not passed")

        response = format_business_response(
            tool_name=tool_name,
            question=question,
            verified_response=verified_response
        )

        return {
            "response": response,
            "error": ""
        }

    except Exception as error:

        return {
            "error": f"Response formatting failed: {error}"
        }


def final_unsupported_question(state: FinalAgentState) -> dict:

    return {
        "response": (
            "This question is outside the scope of the "
            "available LaDe supply chain analytics tools. "
            "Please ask a question related to delivery performance, "
            "pickup performance, pickup risk, courier productivity, "
            "demand analysis, operational bottlenecks, "
            "or capacity planning."
        ),
        "verification_status": "NOT_APPLICABLE"
    }


def final_handle_error(state: FinalAgentState) -> dict:

    error_message = state.get(
        "error",
        "Unknown workflow error"
    )

    return {
        "response": (
            "The analytics request could not be completed "
            "reliably. Please try again."
        ),
        "error": error_message,
        "verification_status": "FAILED"
    }


def route_after_tool_selection(state: FinalAgentState) -> str:

    if state.get("error"):
        return "handle_error"

    selected_tool = state.get("selected_tool")

    if selected_tool not in sql_queries:
        return "unsupported_question"

    return "execute_tool"


def route_after_execution(state: FinalAgentState) -> str:

    if state.get("error"):
        return "handle_error"

    return "validate_data"


def route_after_validation(state: FinalAgentState) -> str:

    if state.get("error"):
        return "handle_error"

    return "select_facts"


def route_after_fact_selection(state: FinalAgentState) -> str:

    if state.get("error"):
        return "handle_error"

    return "verify_response"


def route_after_verification(state: FinalAgentState) -> str:

    if (
        state.get("error")
        or state.get("verification_status") != "PASSED"
    ):
        return "handle_error"

    return "format_response"


def route_after_formatting(state: FinalAgentState) -> str:

    if state.get("error"):
        return "handle_error"

    return "end"


VALIDATION_REGISTRY = {
    'city_delivery_performance': validate_delivery_performance,
    'city_pickup_performance': validate_pickup_performance,
    'pickup_risk_analysis': validate_pickup_risk,
    'courier_productivity': validate_courier_productivity,
    'hourly_demand_analysis': validate_hourly_demand,
    'daily_demand_analysis': validate_daily_demand,
    'operational_bottlenecks': validate_operational_bottlenecks,
    'capacity_planning': validate_capacity_planning,
}


def build_agent():

    workflow = StateGraph(FinalAgentState)

    workflow.add_node("select_tool", final_select_tool)
    workflow.add_node("execute_tool", final_execute_tool)
    workflow.add_node("validate_data", final_validate_data)
    workflow.add_node("select_facts", final_select_facts_guided)
    workflow.add_node("verify_response", final_verify_response)
    workflow.add_node("format_response", final_format_response)
    workflow.add_node(
        "unsupported_question",
        final_unsupported_question
    )
    workflow.add_node("handle_error", final_handle_error)

    workflow.add_edge(START, "select_tool")

    workflow.add_conditional_edges(
        "select_tool",
        route_after_tool_selection,
        {
            "execute_tool": "execute_tool",
            "unsupported_question": "unsupported_question",
            "handle_error": "handle_error"
        }
    )

    workflow.add_conditional_edges(
        "execute_tool",
        route_after_execution,
        {
            "validate_data": "validate_data",
            "handle_error": "handle_error"
        }
    )

    workflow.add_conditional_edges(
        "validate_data",
        route_after_validation,
        {
            "select_facts": "select_facts",
            "handle_error": "handle_error"
        }
    )

    workflow.add_conditional_edges(
        "select_facts",
        route_after_fact_selection,
        {
            "verify_response": "verify_response",
            "handle_error": "handle_error"
        }
    )

    workflow.add_conditional_edges(
        "verify_response",
        route_after_verification,
        {
            "format_response": "format_response",
            "handle_error": "handle_error"
        }
    )

    workflow.add_conditional_edges(
        "format_response",
        route_after_formatting,
        {
            "end": END,
            "handle_error": "handle_error"
        }
    )

    workflow.add_edge("unsupported_question", END)
    workflow.add_edge("handle_error", END)

    return workflow.compile()


final_agent = build_agent()


def ask_agent_detailed(question: str) -> dict:

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please provide a valid question.")

    return final_agent.invoke({
        "question": question.strip()
    })


def ask_agent(question: str) -> str:

    result = ask_agent_detailed(question)

    return result.get(
        "response",
        "No response was generated."
    )
