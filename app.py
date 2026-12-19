
import streamlit as st
import pandas as pd
import json
import time
import urllib.request

from pathlib import Path

# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="LaDe | Supply Chain Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parent
ANALYTICS_DIR = PROJECT_ROOT / "data" / "analytics"

# ============================================================
# 2. CUSTOM STYLING
# ============================================================

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.25);
        padding: 18px;
        border-radius: 12px;
    }

    .main-header {
        background: linear-gradient(110deg, #0f172a, #164e63);
        padding: 28px;
        border-radius: 14px;
        margin-bottom: 24px;
        color: white;
    }

    .main-header h1 {
        color: white;
        font-size: 32px;
        margin-bottom: 8px;
    }

    .main-header p {
        color: #cbd5e1;
        margin-bottom: 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. DATA LOADING
# ============================================================


@st.cache_data
def load_analytics(name):
    return pd.read_parquet(
        ANALYTICS_DIR / f"{name}.parquet"
    )


@st.cache_data
def load_validation_report():

    path = PROJECT_ROOT / "docs" / "validation_report.json"

    if path.exists():
        return json.loads(
            path.read_text(encoding="utf-8")
        )

    return {}


def check_ollama():

    try:
        with urllib.request.urlopen(
            "http://localhost:11434/api/tags",
            timeout=3
        ) as response:

            data = json.load(response)

        models = [
            model["name"]
            for model in data.get("models", [])
        ]

        return "qwen2.5:7b" in models

    except Exception:
        return False


# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.title("📦 LaDe Intelligence")

    st.caption("Supply Chain Decision Support Platform")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Business Overview",
            "AI Supply Chain Analyst",
            "Intelligent Recommendations",
            "System Information"
        ]
    )

    st.divider()

    st.subheader("Technology Stack")

    st.caption("AWS S3 • Athena • Python")
    st.caption("LangGraph • Qwen 2.5 • Ollama")
    st.caption("Streamlit • Tableau")

    st.divider()

    if check_ollama():
        st.success("Local AI model available")
    else:
        st.warning("Ollama or model unavailable")

    st.caption("Version 1.0 | Historical LaDe Analytics")


# ============================================================
# 5. APPLICATION HEADER
# ============================================================

st.markdown("""
<div class="main-header">
    <h1>LaDe | Supply Chain Intelligence</h1>
    <p>
        Agentic AI · Cloud Analytics · Operational Decision Support
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 6. BUSINESS OVERVIEW
# ============================================================

if page == "Business Overview":

    st.header("Business Overview")

    st.caption(
        "Historical operational metrics from validated analytics exports."
    )

    try:

        delivery = load_analytics(
            "city_delivery_performance"
        )

        pickup = load_analytics(
            "city_pickup_performance"
        )

        capacity = load_analytics(
            "capacity_planning"
        )

        risk = load_analytics(
            "pickup_risk_analysis"
        )

        total_deliveries = int(
            delivery["total_deliveries"].sum()
        )

        total_pickups = int(
            pickup["total_pickups"].sum()
        )

        delayed_pickups = int(
            pickup["delayed_pickups"].sum()
        )

        on_time_pickups = int(
            pickup["on_time_pickups"].sum()
        )

        on_time_pct = (
            on_time_pickups / total_pickups * 100
        )

        critical_pickups = int(
            risk.loc[
                risk["risk_category"] == "Critical Risk",
                "total_pickups"
            ].sum()
        )

        shortage = int(
            capacity["capacity_gap"].clip(lower=0).sum()
        )

        surplus = int(
            -capacity["capacity_gap"].clip(upper=0).sum()
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            f"{total_deliveries + total_pickups:,}"
        )

        col2.metric(
            "Total Deliveries",
            f"{total_deliveries:,}"
        )

        col3.metric(
            "Total Pickups",
            f"{total_pickups:,}"
        )

        col4.metric(
            "On-Time Pickup Rate",
            f"{on_time_pct:.2f}%"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Delayed Pickups",
            f"{delayed_pickups:,}"
        )

        col2.metric(
            "Critical Risk Pickups",
            f"{critical_pickups:,}"
        )

        col3.metric(
            "Shortage Courier-Days",
            f"{shortage:,}"
        )

        col4.metric(
            "Surplus Courier-Days",
            f"{surplus:,}"
        )

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("Delivery Performance")

            st.caption("Average delivery duration in minutes")

            st.bar_chart(
                delivery.set_index("city_name")[
                    "avg_delivery_mins"
                ]
            )

        with right:

            st.subheader("Pickup Performance")

            st.caption("On-time pickup percentage by city")

            st.bar_chart(
                pickup.set_index("city_name")[
                    "on_time_pct"
                ]
            )

        left, right = st.columns(2)

        with left:

            st.subheader("Capacity Planning")

            capacity_summary = (
                capacity.groupby("city_name")[
                    ["active_couriers", "required_couriers"]
                ]
                .sum()
            )

            st.bar_chart(capacity_summary)

            st.caption(
                "Aggregated courier-days. Planning target: "
                "10 pickups per courier-day."
            )

        with right:

            st.subheader("Pickup Risk Distribution")

            risk_summary = (
                risk.groupby("risk_category")[
                    "total_pickups"
                ].sum()
            )

            risk_summary = risk_summary.drop(
                "On Time",
                errors="ignore"
            )

            st.bar_chart(risk_summary)

        st.divider()

        st.subheader("Explore Analytics Data")

        dataset = st.selectbox(
            "Select dataset",
            [
                "city_delivery_performance",
                "city_pickup_performance",
                "pickup_risk_analysis",
                "courier_productivity",
                "hourly_demand_analysis",
                "daily_demand_analysis",
                "operational_bottlenecks",
                "capacity_planning"
            ]
        )

        selected_data = load_analytics(dataset)

        st.dataframe(
            selected_data,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download CSV",
            selected_data.to_csv(index=False),
            file_name=f"{dataset}.csv",
            mime="text/csv"
        )

    except Exception as exc:

        st.error(f"Unable to load analytics: {exc}")


# ============================================================
# 7. AI SUPPLY CHAIN ANALYST
# ============================================================

elif page == "AI Supply Chain Analyst":

    st.header("AI Supply Chain Analyst")

    st.caption(
        "Ask business questions using LangGraph, "
        "Amazon Athena and local Qwen AI."
    )

    st.info(
        "Each submitted analytics question may execute "
        "an Athena query and incur a small AWS charge."
    )

    examples = [
        "Which city has the fastest deliveries?",
        "Which city has the highest pickup delay rate?",
        "Which hour has the highest pickup demand?",
        "Which city has the highest courier productivity?",
        "Which city and date had the largest single-day "
        "capacity shortage, and how many additional "
        "couriers were required?",
        "Custom question"
    ]

    with st.form("analytics_form"):

        selected = st.selectbox(
            "Select an example question",
            examples
        )

        custom = st.text_area(
            "Or enter your own question",
            placeholder="Ask a supply chain analytics question..."
        )

        submitted = st.form_submit_button(
            "Analyze Question",
            type="primary"
        )

    if submitted:

        question = custom.strip() or selected

        st.session_state.pop("analytics_result", None)

        if question == "Custom question":

            st.warning("Please enter a question.")

        else:

            try:

                from src.agentic_analytics import (
                    ask_agent_detailed
                )

                start = time.perf_counter()

                with st.spinner(
                    "Selecting analytics tool, retrieving data "
                    "and verifying business facts..."
                ):

                    result = ask_agent_detailed(question)

                st.session_state["analytics_result"] = {
                    "result": result,
                    "elapsed": time.perf_counter() - start
                }

            except Exception as exc:

                st.error(f"Analytics execution failed: {exc}")

    saved = st.session_state.get("analytics_result")

    if saved:

        result = saved["result"]

        if result.get("error"):

            st.error(str(result["error"]))

        else:

            tool = result.get("selected_tool", "Unknown")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Analytics Tool",
                str(tool).replace("_", " ").title()
            )

            col2.metric(
                "Verification",
                result.get("verification_status") or "N/A"
            )

            col3.metric(
                "Response Time",
                f"{saved['elapsed']:.2f}s"
            )

            st.divider()

            st.markdown(
                result.get("response", "No response available.")
            )

            with st.expander("Verified Supporting Evidence"):

                st.json(
                    result.get("verified_response") or {}
                )

            with st.expander("Retrieved Analytics Data"):

                raw_data = result.get("raw_data")

                if isinstance(raw_data, list) and raw_data:

                    st.dataframe(
                        pd.DataFrame(raw_data),
                        use_container_width=True
                    )

                else:

                    st.write("No analytics data retrieved.")


# ============================================================
# 8. INTELLIGENT RECOMMENDATIONS
# ============================================================

elif page == "Intelligent Recommendations":

    st.header("Intelligent Recommendations")

    st.caption(
        "Retrieve evidence-based operational recommendations."
    )

    examples = [
        "How can we improve delivery performance?",
        "Show pickup risk analysis recommendations",
        "What recommendations do you have for capacity shortages?",
        "Show courier productivity recommendations",
        "Show operational bottleneck recommendations",
        "Custom question"
    ]

    with st.form("recommendation_form"):

        selected = st.selectbox(
            "Select a recommendation topic",
            examples
        )

        custom = st.text_area(
            "Or enter your own question",
            placeholder="What actions should the business take?"
        )

        submitted = st.form_submit_button(
            "Generate Recommendations",
            type="primary"
        )

    if submitted:

        question = custom.strip() or selected

        st.session_state.pop("recommendation_result", None)

        if question == "Custom question":

            st.warning("Please enter a question.")

        else:

            try:

                from src.recommendation_engine import (
                    ask_recommendations
                )

                start = time.perf_counter()

                with st.spinner(
                    "Retrieving prioritized business recommendations..."
                ):

                    result = ask_recommendations(question)

                st.session_state["recommendation_result"] = {
                    "result": result,
                    "elapsed": time.perf_counter() - start
                }

            except Exception as exc:

                st.error(f"Recommendation execution failed: {exc}")

    saved = st.session_state.get("recommendation_result")

    if saved:

        result = saved["result"]

        recommendations = result.get("recommendations") or []

        if result.get("error"):

            st.error(str(result["error"]))

        elif not recommendations:

            st.warning(
                result.get("response")
                or "No matching recommendations found."
            )

            st.caption(
                "Try an explicit analytics topic if a broad "
                "question produces no matching recommendations."
            )

        else:

            col1, col2 = st.columns(2)

            col1.metric(
                "Recommendations",
                len(recommendations)
            )

            col2.metric(
                "Response Time",
                f"{saved['elapsed']:.2f}s"
            )

            for rec in recommendations:

                if hasattr(rec, "model_dump"):
                    rec = rec.model_dump()

                with st.container(border=True):

                    st.subheader(
                        rec.get("title", "Recommendation")
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Severity",
                        str(rec.get("severity", "N/A"))
                    )

                    col2.metric(
                        "Urgency",
                        str(rec.get("urgency", "N/A"))
                    )

                    col3.metric(
                        "Priority Score",
                        str(rec.get("priority_score", "N/A"))
                    )

                    st.markdown("**Business Issue**")
                    st.write(rec.get("business_issue", ""))

                    st.markdown("**Recommended Action**")
                    st.write(rec.get("recommended_action", ""))

                    st.markdown("**Implementation Steps**")

                    for i, step in enumerate(
                        rec.get("action_steps") or [], 1
                    ):
                        st.write(f"{i}. {step}")

                    st.markdown("**Expected Benefit**")
                    st.write(rec.get("expected_benefit", ""))

                    st.markdown("**Monitoring KPIs**")

                    for kpi in rec.get("monitoring_kpis") or []:
                        st.write(f"• {kpi}")

                    with st.expander("Supporting Evidence"):

                        st.json(rec.get("evidence") or {})

                    with st.expander("Assumptions and Limitations"):

                        for item in rec.get("assumptions") or []:
                            st.write(f"• {item}")

                        for item in rec.get("limitations") or []:
                            st.write(f"• {item}")

            with st.expander("Recommendation Filters"):

                st.json(result.get("filters") or {})


# ============================================================
# 9. SYSTEM INFORMATION
# ============================================================

elif page == "System Information":

    st.header("System Information")

    st.subheader("Project Architecture")

    st.code("""
LaDe Historical Dataset
        |
Python Data Processing
        |
Amazon S3 Data Lake
        |
Amazon Athena SQL Analytics
        |
Validated Business Facts
        |
LangGraph + Qwen 2.5 + Ollama
        |
AI Insights & Recommendations
        |
Streamlit Application / Tableau Dashboards
    """, language="text")

    st.subheader("Validation Results")

    report = load_validation_report()

    if report:

        st.write(
            "Overall status:",
            report.get("overall_status")
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Records",
            f"{report.get('total_records', 0):,}"
        )

        col2.metric(
            "Analytics Datasets",
            report.get("analytics_datasets_validated", 0)
        )

        col3.metric(
            "Tableau Dashboards",
            report.get("tableau_dashboards", 0)
        )

        with st.expander("Complete Validation Report"):

            st.json(report)

        st.subheader("Known Limitations")

        for limitation in report.get("known_limitations", []):
            st.write(f"• {limitation}")

    else:

        st.warning("Validation report unavailable.")

    st.subheader("Deployment Information")

    st.write(
        "This application runs locally using Streamlit, "
        "Ollama and the configured AWS CLI profile."
    )

    st.caption(
        "Local analytics exports support the business overview. "
        "AI analytics questions use the existing Athena integration."
    )


# ============================================================
# 10. FOOTER
# ============================================================

st.divider()

st.caption(
    "LaDe Supply Chain Intelligence | Version 1.0 | "
    "Historical Analytics & Agentic AI Decision Support"
)
