import json
import os
import urllib.error
import urllib.request

from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZONE_LOOKUP_PATH = (
    PROJECT_ROOT / "data" / "reference" / "taxi_zone_lookup.csv"
)

API_URL = os.getenv(
    "API_URL",
    "http://host.docker.internal:8000",
)

NY_TIMEZONE = ZoneInfo("America/New_York")


st.set_page_config(
    page_title="NYC Ride Demand Forecast",
    page_icon="🚕",
    layout="wide",
)


@st.cache_data
def load_taxi_zones():
    zones = pd.read_csv(ZONE_LOOKUP_PATH)

    zones = zones.dropna(
        subset=["LocationID", "Borough", "Zone"]
    )

    zones = zones[
        zones["Borough"].isin(
            [
                "Manhattan",
                "Brooklyn",
                "Queens",
                "Bronx",
                "Staten Island",
            ]
        )
    ]

    zones["LocationID"] = zones["LocationID"].astype(int)

    return zones.sort_values(["Borough", "Zone"])


st.title("🚕 NYC Ride Demand Forecast")

st.markdown(
    "Predict hourly ride demand across New York City "
    "using Apache Spark and machine learning."
)

st.caption(
    "DATA 226 | Big Data and Data Warehouse | Group Project"
)


# Dataset overview
st.subheader("Dataset overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Historical trips", "494.3M")

with col2:
    st.metric("Monthly Parquet files", "24")

with col3:
    st.metric("Aggregated records", "4.24M")

with col4:
    st.metric("NYC boroughs", "5")

st.divider()


# Load the official NYC TLC taxi zone lookup table
try:
    zones = load_taxi_zones()

except Exception as error:
    st.error(f"Unable to load taxi zone lookup: {error}")
    st.stop()


# Sidebar inputs
with st.sidebar:
    st.header("Choose a scenario")

    boroughs = [
        "Manhattan",
        "Brooklyn",
        "Queens",
        "Bronx",
        "Staten Island",
    ]

    selected_borough = st.selectbox(
        "Borough",
        options=boroughs,
        index=0,
    )

    borough_zones = zones[
        zones["Borough"] == selected_borough
    ]

    zone_options = {
        f"{row.Zone} (ID: {row.LocationID})": row.LocationID
        for row in borough_zones.itertuples()
    }

    zone_names = list(zone_options.keys())

    default_index = 0

    if "Midtown Center (ID: 161)" in zone_names:
        default_index = zone_names.index(
            "Midtown Center (ID: 161)"
        )

    selected_zone = st.selectbox(
        "Pickup location",
        options=zone_names,
        index=default_index,
    )

    pickup_location_id = int(zone_options[selected_zone])

    zone_name = selected_zone.rsplit(" (ID:", 1)[0]

    pickup_date = st.date_input(
        "Pickup date",
        value=datetime.now(NY_TIMEZONE).date(),
    )

    hour_options = list(range(24))

    pickup_hour = st.selectbox(
        "Pickup hour",
        options=hour_options,
        index=8,
        format_func=lambda hour: (
            datetime.strptime(str(hour), "%H")
            .strftime("%I:00 %p")
        ),
    )

    st.caption(
        "All pickup dates and times use New York local time "
        "(EST/EDT)."
    )

    predict_button = st.button(
        "Predict ride demand",
        type="primary",
        use_container_width=True,
    )

    st.divider()

    st.caption("Data source: NYC TLC Trip Record Data")


# Prediction request
if predict_button:

    pickup_datetime = datetime.combine(
        pickup_date,
        time(hour=pickup_hour),
        tzinfo=NY_TIMEZONE,
    )

    request_body = {
        "pickup_hour": pickup_datetime.isoformat(),
        "pickup_location_id": pickup_location_id,
    }

    request = urllib.request.Request(
        f"{API_URL}/predict",
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with st.spinner("Generating ride demand prediction..."):

            with urllib.request.urlopen(
                request,
                timeout=60,
            ) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

        predicted_count = round(
            result["predicted_trip_count"]
        )

        st.success("Prediction generated successfully.")

        st.subheader("Ride demand forecast")

        result_col, location_col = st.columns([1, 2])

        with result_col:
            st.metric(
                label="Estimated rides during this hour",
                value=f"{predicted_count:,} rides",
            )

        with location_col:
            st.markdown(f"### {zone_name}")
            st.write(f"Borough: {selected_borough}")
            st.caption(
                f"NYC TLC pickup location ID: "
                f"{pickup_location_id}"
            )

        st.subheader("Selected scenario")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.write("**Pickup date**")
            st.write(
                pickup_date.strftime("%B %d, %Y")
            )

        with col2:
            st.write("**Pickup hour**")
            st.write(
                pickup_datetime.strftime("%I:%M %p %Z")
            )

        with col3:
            st.write("**Pickup location**")
            st.write(zone_name)

        st.info(
            f"The model estimates approximately "
            f"{predicted_count:,} rides starting in "
            f"{zone_name}, {selected_borough}, "
            f"during the selected hour."
        )

    except urllib.error.HTTPError as error:
        error_body = error.read().decode("utf-8")

        st.error(
            f"The API returned an error: "
            f"{error.code} - {error_body}"
        )

    except Exception as error:
        st.error(
            "Could not connect to the FastAPI service. "
            f"Details: {error}"
        )

else:
    st.info(
        "Select a borough, pickup location, date and hour "
        "from the sidebar, then click Predict ride demand."
    )


st.divider()


# Model performance
st.subheader("Model performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Machine learning model", "Linear Regression")

with col2:
    st.metric("MAE", "52.58")
    st.caption("Mean Absolute Error")

with col3:
    st.metric("RMSE", "97.71")
    st.caption("Root Mean Squared Error")


with st.expander("View model and training details"):

    st.write("**Framework:** Apache Spark ML")

    st.write("**Training records:** 2,578,226")

    st.write("**Testing records:** 1,657,379")

    st.write("**Training cutoff:** January 1, 2026")

    st.write("**Maximum iterations:** 20")

    st.write("**Regularization parameter:** 0.1")

    st.write(
        "**Input features:** Hour of day, day of week, "
        "month and pickup location."
    )

    st.write(
        "**Experiment tracking:** MLflow"
    )

    st.caption(
        "The baseline model captures general demand patterns "
        "but does not explicitly account for weather, holidays "
        "or special events."
    )


st.divider()


# System architecture
st.subheader("How the system works")

step1, step2, step3, step4 = st.columns(4)

with step1:
    st.markdown("### 1. User input")
    st.write(
        "Select a pickup location, date and hour."
    )

with step2:
    st.markdown("### 2. FastAPI")
    st.write(
        "Receive the request and prepare model features."
    )

with step3:
    st.markdown("### 3. Spark ML")
    st.write(
        "Generate predictions using the trained "
        "linear regression pipeline."
    )

with step4:
    st.markdown("### 4. Streamlit")
    st.write(
        "Display estimated hourly ride demand."
    )


st.divider()


# Business relevance
st.subheader("Why this matters")

st.write(
    "Ride demand forecasting can help transportation "
    "planners and ride-service operators identify busy "
    "locations, allocate drivers more efficiently and "
    "prepare resources in advance."
)

st.caption(
    "Built with Apache Spark, Spark ML, MLflow, "
    "FastAPI, Streamlit and Docker."
)