import boto3
import pandas as pd
import time

# AWS configuration
PROFILE = "lade-analytics"
REGION = "us-east-1"
DATABASE = "lade_analytics"
BUCKET_NAME = "lade-analytics-data-lake"
WORKGROUP = "primary"

OUTPUT_LOCATION = f"s3://{BUCKET_NAME}/athena-results/"


# Establish AWS session
def get_aws_session():
    return boto3.Session(
        profile_name=PROFILE,
        region_name=REGION
    )


# Connect to Amazon S3
def get_s3_client():
    return get_aws_session().client("s3")


# Connect to Amazon Athena
def get_athena_client():
    return get_aws_session().client("athena")


# Execute SQL queries in Athena
def run_athena_query(query, timeout=120):

    client = get_athena_client()

    response = client.start_query_execution(
        QueryString=query,
        QueryExecutionContext={
            "Database": DATABASE
        },
        ResultConfiguration={
            "OutputLocation": OUTPUT_LOCATION
        },
        WorkGroup=WORKGROUP
    )

    execution_id = response["QueryExecutionId"]

    start_time = time.monotonic()

    # Monitor query execution
    while True:

        execution = client.get_query_execution(
            QueryExecutionId=execution_id
        )

        status = execution["QueryExecution"]["Status"]
        state = status["State"]

        if state == "SUCCEEDED":
            break

        if state in ["FAILED", "CANCELLED"]:
            raise RuntimeError(
                status.get("StateChangeReason", state)
            )

        if time.monotonic() - start_time >= timeout:
            client.stop_query_execution(
                QueryExecutionId=execution_id
            )
            raise TimeoutError("Athena query timed out.")

        time.sleep(1)

    # Retrieve query results
    paginator = client.get_paginator(
        "get_query_results"
    )

    rows = []
    columns = []

    for page in paginator.paginate(
        QueryExecutionId=execution_id
    ):

        result_set = page["ResultSet"]
        page_rows = result_set["Rows"]

        if not columns:
            columns = [
                col["Name"]
                for col in result_set[
                    "ResultSetMetadata"
                ]["ColumnInfo"]
            ]

            page_rows = page_rows[1:]

        for row in page_rows:
            rows.append([
                col.get("VarCharValue")
                for col in row["Data"]
            ])

    return pd.DataFrame(rows, columns=columns)
