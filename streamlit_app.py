import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="centered",
)

st.title("Customer Churn Prediction")
st.write(
    "Fill in the customer details below and submit the form to get a churn prediction "
    "from the FastAPI service."
)


def _check_api_health(base_url: str) -> tuple[bool, str]:
    try:
        resp = requests.get(f"{base_url}/health", timeout=2.5)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("model_loaded") and data.get("scaler_loaded"):
                return True, "API Online (Model & Scaler ready)"
            return True, "API Online (Check model/scaler state)"
        return False, f"API returned status {resp.status_code}"
    except requests.RequestException:
        return False, "API Offline / Unreachable"


with st.sidebar:
    st.header("Service Status")
    is_healthy, status_message = _check_api_health(API_URL)
    if is_healthy:
        st.success(status_message)
    else:
        st.error(status_message)
    st.caption(f"Target API: `{API_URL}`")

with st.form("churn_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=650,
            step=1,
        )
        gender = st.selectbox(
            "Gender",
            options=["Male", "Female"],
            index=0,
        )
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=120,
            value=35,
            step=1,
        )
        tenure = st.number_input(
            "Tenure (years with bank)",
            min_value=0,
            max_value=50,
            value=5,
            step=1,
        )
        has_cr_card = st.selectbox(
            "Has Credit Card",
            options=[1, 0],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
            index=0,
        )

    with col2:
        balance = st.number_input(
            "Account Balance",
            min_value=0.0,
            max_value=10_000_000.0,
            value=50000.0,
            step=500.0,
        )
        num_of_products = st.number_input(
            "Number of Products",
            min_value=1,
            max_value=10,
            value=1,
            step=1,
        )
        is_active_member = st.selectbox(
            "Is Active Member",
            options=[1, 0],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
            index=0,
        )
        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            max_value=10_000_000.0,
            value=75000.0,
            step=1000.0,
        )

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    payload = {
        "CreditScore": int(credit_score),
        "Gender": gender,
        "Age": int(age),
        "Tenure": int(tenure),
        "Balance": float(balance),
        "NumOfProducts": int(num_of_products),
        "HasCrCard": int(has_cr_card),
        "IsActiveMember": int(is_active_member),
        "EstimatedSalary": float(estimated_salary),
    }

    try:
        with st.spinner("Contacting prediction API..."):
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=10.0,
            )

        if response.status_code == 200:
            result = response.json()
            pred = int(result["prediction"])
            st.metric(label="Raw Model Output (Exited)", value=pred)
            if pred == 1:
                st.warning("Customer likely to churn (Exited = 1).")
            else:
                st.success("Customer unlikely to churn (Exited = 0).")
        elif response.status_code == 422:
            st.error(f"Invalid input data rejected by API (422): {response.text}")
        elif response.status_code >= 500:
            st.error(f"Internal API error ({response.status_code}): {response.text}")
        else:
            st.error(f"Unexpected API response ({response.status_code}): {response.text}")
    except requests.ConnectionError:
        st.error(
            f"Cannot reach FastAPI at {API_URL}. Make sure the API server is running on port 8000."
        )
    except requests.Timeout:
        st.error("The API request timed out. Please try again.")
    except requests.RequestException as exc:
        st.error(f"Network error while calling API: {exc}")
