import json
import os
import urllib.error
import urllib.request
from datetime import datetime

import streamlit as st


API_URL = os.getenv(
    "API_URL",
    "http://host.docker.internal:8000",
)


st.set_page_config(
    page_title="NYC Ride Demand Forecast",
    page_icon="🚕",
    layout="centered",
)


st.title("NYC Ride Demand Forecast")
st.write(
    "Predict the expected number of rides for a selected "
    "pickup location and hour."
)


st.subheader("Prediction inputs")

pickup_date = st.date_input(
    "Pickup date",
    value=datetime(2026, 1, 1).date(),
)

pickup_time = st.time_input(
    "Pickup time",
    value=datetime(2026, 1, 1, 8, 0).time(),
)

pickup_location_id = st.number_input(
    "Pickup location ID",
    min_value=1,
    max_value=265,
    value=161,
    step=1,
)


if st.button("Predict ride demand", type="primary"):
    pickup_datetime = datetime.combine(
        pickup_date,
        pickup_time,
    )

    request_body = {
        "pickup_hour": pickup_datetime.isoformat(),
        "pickup_location_id": int(pickup_location_id),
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
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))

        st.success("Prediction generated successfully.")

        st.metric(
            "Predicted trip count",
            f"{result['predicted_trip_count']:.2f}",
        )

        st.write(
            f"**Pickup hour:** {result['pickup_hour']}"
        )
        st.write(
            f"**Pickup location ID:** "
            f"{result['pickup_location_id']}"
        )

    except urllib.error.HTTPError as error:
        error_body = error.read().decode("utf-8")
        st.error(
            f"API returned an error: "
            f"{error.code} - {error_body}"
        )

    except Exception as error:
        st.error(
            "Could not connect to the FastAPI service. "
            f"Details: {error}"
        )


st.caption(f"FastAPI service: {API_URL}")