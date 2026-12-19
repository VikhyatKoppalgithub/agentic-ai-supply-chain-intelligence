# Agentic AI Supply Chain Intelligence

An end-to-end supply chain decision-support platform combining AWS cloud analytics, Agentic AI, interactive dashboards, and evidence-based business recommendations across more than one million logistics records.

![Python](https://img.shields.io/badge/Python-3.14-blue)
![AWS](https://img.shields.io/badge/AWS-Cloud_Analytics-orange)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-green)
![Tableau](https://img.shields.io/badge/Tableau-Business_Intelligence-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-black)

## Project at a Glance

| Metric | Scale |
|---|---:|
| Total logistics records | 1,003,468 |
| Delivery records | 472,353 |
| Pickup records | 531,115 |
| Business analytics domains | 8 |
| Reusable Athena views | 8 |
| Tableau dashboards | 6 |
| Tableau worksheets | 39 |
| Development notebooks | 8 |
| Streamlit application pages | 4 |

## Business Problem

Logistics organizations generate large volumes of operational data but often struggle to convert fragmented information into timely business decisions.

Traditional reporting requires analysts to manually query databases, investigate operational bottlenecks, interpret performance metrics, and communicate recommendations to stakeholders.

This project addresses these challenges through an integrated analytics platform that enables users to:

- Monitor delivery and pickup performance.
- Identify operational bottlenecks and delayed shipments.
- Evaluate courier productivity.
- Analyze hourly and daily demand patterns.
- Assess workforce capacity requirements.
- Ask business questions using natural language.
- Receive prioritized, evidence-based operational recommendations.

## Solution Architecture

```mermaid
flowchart TD
    A[LaDe Logistics Dataset] --> B[Python Data Processing]
    B --> C[Cleaned Parquet Files]
    C --> D[Amazon S3 Data Lake]
    D --> E[Amazon Athena]
    E --> F[SQL Analytics and Business Views]
    F --> G[Python Analytics Integration]
    G --> H[LangGraph AI Analytics Agent]
    G --> I[Local Analytics Exports]
    H --> J[Deterministic Fact Validation]
    J --> K[Verified Business Responses]
    I --> L[Tableau Dashboards]
    I --> M[Intelligent Recommendation Engine]
    K --> N[Streamlit Application]
    M --> N
    I --> N
    O[Qwen 2.5 via Ollama] --> H
    O --> M
```

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Processing | Pandas, NumPy, PyArrow |
| Cloud Storage | Amazon S3 |
| Cloud Analytics | Amazon Athena |
| AWS Integration | Boto3, AWS CLI, AWS IAM |
| Agentic AI | LangGraph, LangChain Core |
| Local Language Model | Qwen 2.5 7B, Ollama |
| Business Intelligence | Tableau |
| Application | Streamlit |
| Development | VS Code, Jupyter Notebooks |
| Version Control | Git, GitHub |

## Dataset

The project uses the LaDe last-mile logistics dataset, containing historical pickup and delivery operations across multiple cities.

The processed analytical dataset consists of:

- 472,353 delivery records.
- 531,115 pickup records.
- 1,003,468 combined operational records.

Data attributes include order identifiers, courier identifiers, operational timestamps, city information, pickup delays, and delivery durations.

The combined record count represents operational records rather than confirmed unique orders across both datasets.

Original dataset and research attribution:

LaDe: The First Comprehensive Last-mile Delivery Dataset from Industry.

Raw and processed datasets are excluded from this repository pending redistribution and privacy review.

## Data Engineering Pipeline

1. Explore and profile raw logistics datasets.
2. Clean and validate operational records.
3. Engineer delivery duration, pickup delay, temporal, and risk-related features.
4. Convert processed datasets into compressed Parquet files.
5. Upload processed datasets to Amazon S3.
6. Register external tables for Amazon Athena.
7. Develop reusable SQL analytics queries and views.
8. Retrieve analytical results through Boto3.
9. Export analytical datasets for visualization and recommendations.

## Business Analytics Domains

| Domain | Business Objective |
|---|---|
| Delivery Performance | Evaluate city-level delivery efficiency |
| Pickup Performance | Monitor pickup delays and on-time performance |
| Pickup Risk Analysis | Identify historical delay severity |
| Courier Productivity | Evaluate courier workload and efficiency |
| Hourly Demand Analysis | Identify peak operational hours |
| Daily Demand Analysis | Analyze daily demand fluctuations |
| Operational Bottlenecks | Identify high-delay operational segments |
| Capacity Planning | Estimate courier staffing requirements |

## Agentic AI Analytics

The AI Supply Chain Analyst uses LangGraph to orchestrate natural-language business analytics.

```mermaid
flowchart TD
    A[User Business Question] --> B[Analytics Tool Selection]
    B --> C{Supported Question?}
    C -->|No| D[Unsupported Question Response]
    C -->|Yes| E[Execute Analytics Query]
    E --> F[Deterministic Data Validation]
    F --> G[LLM Guided Fact Selection]
    G --> H[Fact and Dependency Verification]
    H --> I{Verification Passed?}
    I -->|Yes| J[Format Verified Business Response]
    I -->|No| K[Error Handling]
```

### Key Capabilities

- Natural-language analytics tool selection.
- Hybrid rule-based and LLM-assisted routing.
- Execution of predefined business analytics queries.
- Deterministic calculation and validation of business metrics.
- Structured fact selection.
- Verification of supporting evidence.
- Controlled response formatting.
- Unsupported question handling.

The language model does not independently calculate business KPIs. Numerical findings are derived from analytical data and deterministic validation functions.

This design reduces hallucination risk without claiming that every possible AI response is error-free.

### Example Business Questions

- Which city has the highest average delivery duration?
- What is the overall pickup on-time percentage?
- How many pickups are classified as critical risk?
- Which city has the highest courier productivity?
- What is the busiest pickup hour?
- Which date recorded the highest pickup demand?
- Where are the largest operational bottlenecks?
- Which city and date experienced the largest capacity shortage?

## Intelligent Recommendation Engine

The recommendation engine converts validated historical business findings into prioritized operational actions.

Each recommendation includes:

- Identified business issue.
- Supporting quantitative evidence.
- Recommended operational action.
- Implementation steps.
- Severity and urgency classification.
- Priority score.
- Suggested implementation horizon.
- Suggested business owner.
- Monitoring KPIs.
- Assumptions and limitations.

Recommendations support human decision-making rather than automatically executing operational changes.

## Tableau Business Intelligence

### Download the Interactive Tableau Workbook

[Download Tableau Packaged Workbook (.twbx)](tableau/LaDe_Supply_Chain_Analytics.twbx)

The packaged workbook contains all six interactive dashboards
and seven embedded analytical datasets.

Download and open the workbook using Tableau Desktop or
Tableau Reader to explore the dashboards, filters, and
operational KPIs.

The dashboards use historical analytical extracts rather
than a live AWS connection.



Six interactive dashboards were developed using exported analytical datasets.

| Dashboard | Focus |
|---|---|
| Delivery Performance | Delivery efficiency and duration anomalies |
| Pickup Performance | On-time performance and pickup delays |
| Demand Analysis | Hourly and daily operational demand |
| Pickup Risk Analysis | Historical delay severity and risk distribution |
| Courier Productivity | Courier workload and delivery efficiency |
| Capacity Planning | Estimated workforce shortages and surpluses |

The Tableau workbook contains 39 worksheets and uses local analytical exports rather than a live AWS connection.

The packaged workbook is currently excluded from version control because it contains embedded data.

**Delivery Performance**

![Delivery Performance](docs/screenshots/tableau/01_Delivery_Performance.png)

**Pickup Performance**

![Pickup Performance](docs/screenshots/tableau/02_Pickup_Performance.png)

**Demand Analysis**

![Demand Analysis](docs/screenshots/tableau/03_Demand_Analysis.png)

**Pickup Risk Analysis**

![Pickup Risk Analysis](docs/screenshots/tableau/04_Pickup_Risk_Analysis.png)

**Courier Productivity**

![Courier Productivity](docs/screenshots/tableau/05_Courier_Productivity.png)

**Capacity Planning**

![Capacity Planning](docs/screenshots/tableau/06_Capacity_Planning.png)

## Streamlit Application

The application provides four integrated modules:

### Business Overview

Executive KPIs, operational charts, and analytical dataset exploration.

**Business Overview**

![Business Overview](docs/screenshots/streamlit/01_Business_Overview.png)

### AI Supply Chain Analyst

Natural-language business questions, analytics tool execution, verified findings, supporting evidence, and response-time reporting.

**AI Analyst Query**

![AI Analyst Query](docs/screenshots/streamlit/02_AI_Analyst_Query.png)

**AI Analyst Response**

![AI Analyst Response](docs/screenshots/streamlit/03_AI_Analyst_Response.png)

### Intelligent Recommendations

Prioritized business recommendations with evidence, implementation steps, and monitoring KPIs.

**Recommendations Query**

![Recommendations Query](docs/screenshots/streamlit/04_Recommendations_Query.png)

**Recommendations Response**

![Recommendations Response](docs/screenshots/streamlit/05_Recommendations_Response.png)

### System Information

Technology stack, system details, and project validation information.

**System Architecture**

![System Architecture](docs/screenshots/streamlit/06_System_Architecture.png)

**System Validation**

![System Validation](docs/screenshots/streamlit/07_System_Validation.png)

## Key Business Findings

| Finding | Business Insight |
|---|---|
| 97.85% overall pickup on-time rate | Strong aggregate performance with localized improvement opportunities |
| 11,407 delayed pickups | Opportunity to investigate delay drivers |
| 319.79-minute average delivery duration in Chongqing | Prioritize investigation of delivery inefficiencies |
| 29.42 deliveries per active courier-day in Shanghai | Historical productivity benchmark |
| 85,101 pickups during the 10 AM hour across observed dates | Peak-hour resource allocation opportunity |
| 141 additional courier-days required in the largest single-day shortage | Modeled staffing improvement opportunity |
| 2,602 critical-risk pickups | Prioritize investigation of severe historical delays |

Capacity estimates use an assumed planning target of 10 pickups per courier-day. These estimates are not empirically optimized staffing requirements.

The findings identify historical patterns and operational opportunities, not proven causal relationships.

## Project Structure

```text
agentic-ai-supply-chain-intelligence/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|
|-- notebooks/
|   |-- 01_data_exploration.ipynb
|   |-- 02_aws_s3_upload.ipynb
|   |-- 03_athena_schema_setup.ipynb
|   |-- 04_athena_business_analytics.ipynb
|   |-- 05_aws_python_integration.ipynb
|   |-- 06_agentic_ai_langgraph.ipynb
|   |-- 07_intelligent_recommendations.ipynb
|   |-- 08_end_to_end_testing.ipynb
|
|-- src/
|   |-- aws_connector.py
|   |-- agentic_analytics.py
|   |-- recommendation_engine.py
|
|-- sql/
|   |-- business_analytics/
|   |-- views/
|   |-- create_delivery_table.sql
|   |-- create_pickup_table.sql
|   |-- validate_views.sql
|
|-- docs/
|   |-- agentic_ai_architecture.md
|   |-- validation_report.json
|   |-- evaluation/
|
|-- data/                 # Local, excluded from Git
|-- tableau/              # Local packaged workbook
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/VikhyatKoppalgithub/agentic-ai-supply-chain-intelligence.git
cd agentic-ai-supply-chain-intelligence
```

### 2. Create a Virtual Environment

The original development environment uses Python 3.14.6.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Configure AWS

Install AWS CLI and configure authorized local development authentication.

Create your own S3 bucket, Athena database, and query output location.

Update the AWS configuration in the source modules, notebooks, and SQL scripts to match your environment.

Never commit AWS credentials or authentication tokens.

### 4. Configure the Local Language Model

Install Ollama separately and download the Qwen model.

```bash
ollama pull qwen2.5:7b
```

Start the Ollama server if it is not already running.

```bash
ollama serve
```

### 5. Prepare Analytical Data

Obtain the original LaDe dataset from its authorized distribution source.

Create the local data directories and execute the relevant preprocessing, AWS setup, and analytics notebooks after reviewing their configuration and cloud operations.

Generate the analytical exports and recommendation artifacts required by the application.

The repository does not include the original datasets or pre-generated analytical data, so cloning alone is insufficient to run the complete application.

### 6. Launch Streamlit

From the project root, with the virtual environment active:

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local application at:

http://127.0.0.1:8501

## Testing and Validation

| Validation Area | Result |
|---|---|
| Local and cloud record-count reconciliation | Passed |
| Business analytics exports | Validated |
| Recommendation domain regression | 8/8 passed |
| Recommendation edge-case validation | 7/7 passed |
| Targeted AI routing regression | 4/4 passed |
| Targeted Streamlit regression | 3/3 passed |
| Tableau package integrity | Passed |
| Installed dependency version validation | 17/17 passed |

Overall validation status: PASS_WITH_KNOWN_LIMITATIONS.

Detailed reports:

- [Validation Report](docs/validation_report.json)
- [Agentic AI Architecture](docs/agentic_ai_architecture.md)
- [Evaluation Reports](docs/evaluation/)

## Security and Cost Management

- AWS authentication through authorized local profiles.
- No hardcoded access keys required.
- Sensitive files and local datasets excluded through Git ignore rules.
- Compressed Parquet storage to reduce data volume.
- Reusable Athena analytics views.
- Local LLM inference without paid LLM API calls.

AWS storage and query execution may incur charges. Users should configure billing alerts and review AWS pricing before executing cloud operations.

## Known Limitations

- Analytics are based on historical operational records.
- Pickup risk classifications are historical rather than predictive.
- Capacity planning uses an assumed productivity target.
- Natural-language testing covers representative scenarios rather than every possible question.
- Cloud reconciliation validates counts and selected KPIs, not complete row-level equality.
- Tableau validation checks package integrity rather than every rendered visualization.
- Full fresh-kernel notebook execution and clean-environment installation remain unverified.
- Local model performance depends on available hardware.

## Future Enhancements

- Predictive demand forecasting.
- Dynamic workforce optimization.
- Multi-agent collaboration.
- Automated data refresh pipelines.
- Amazon Redshift integration.
- Containerized deployment.
- Expanded automated evaluation and monitoring.

## Author

Vikhyat Koppal

GitHub: https://github.com/VikhyatKoppalgithub

## Acknowledgments

The LaDe dataset authors and the open-source communities behind Python, LangGraph, Ollama, and Streamlit.
