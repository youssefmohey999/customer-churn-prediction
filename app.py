from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "churn_model.joblib"
THRESHOLD = 0.5  # same as main.py; change if you tune it
CONTRACT_MAP = {"Month-to-Month": 0, "One Year": 1, "Two Year": 2}
REQUIRED_COLS = [
    "tenure_months",
    "support_calls",
    "late_payments",
    "satisfaction_score",
    "contract_type",
]

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="centered")


# ---------- Load the model once and cache it ----------
@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH)


artifacts = load_artifacts()


# ---------- Preprocessing (mirrors main.py / the notebook) ----------
def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    scaler = artifacts["scaler"]
    num_cols = artifacts["num_cols"]
    selected = artifacts["selected_features"]

    contract = raw["contract_type"].map(CONTRACT_MAP)
    df = pd.DataFrame(
        {
            "tenure_months": raw["tenure_months"],
            "support_calls": raw["support_calls"],
            "late_payments": raw["late_payments"],
            "satisfaction_score": raw["satisfaction_score"],
            # one-hot with drop_first=True -> Month-to-Month is the baseline
            "contract_type_1": (contract == 1).astype(int),
            "contract_type_2": (contract == 2).astype(int),
        }
    ).astype(float)

    for col in df.columns:
        if col in num_cols:
            i = num_cols.index(col)
            df[col] = (df[col] - scaler.mean_[i]) / scaler.scale_[i]

    return df[selected]


def risk_level(p: float) -> str:
    if p < 0.3:
        return "Low"
    if p < 0.6:
        return "Medium"
    return "High"


def predict(raw: pd.DataFrame) -> pd.DataFrame:
    probs = artifacts["model"].predict_proba(build_features(raw))[:, 1]
    out = raw.copy()
    out["churn_probability"] = probs.round(4)
    out["churn_prediction"] = (probs >= THRESHOLD).astype(int)
    out["risk_level"] = [risk_level(p) for p in probs]
    return out


# ---------- UI ----------
st.title("📉 Customer Churn Prediction")
st.caption("Predict the probability that a customer will churn.")

tab_single, tab_batch = st.tabs(["Single customer", "Batch (CSV)"])

# ----- Single prediction -----
with tab_single:
    with st.form("single_form"):
        col1, col2 = st.columns(2)
        with col1:
            tenure = st.number_input("Tenure (months)", 0, 120, 8)
            calls = st.number_input("Support calls", 0, 100, 4)
            late = st.number_input("Late payments", 0, 100, 3)
        with col2:
            satisfaction = st.slider("Satisfaction score", 1, 10, 3)
            contract = st.selectbox("Contract type", list(CONTRACT_MAP))
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        raw = pd.DataFrame(
            [
                {
                    "tenure_months": tenure,
                    "support_calls": calls,
                    "late_payments": late,
                    "satisfaction_score": satisfaction,
                    "contract_type": contract,
                }
            ]
        )
        res = predict(raw).iloc[0]
        prob = float(res["churn_probability"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Churn probability", f"{prob:.1%}")
        c2.metric("Prediction", "Will churn" if res["churn_prediction"] else "Will stay")
        c3.metric("Risk level", res["risk_level"])
        st.progress(min(max(prob, 0.0), 1.0))

        if res["risk_level"] == "High":
            st.error("High risk: consider a retention offer or proactive outreach.")
        elif res["risk_level"] == "Medium":
            st.warning("Medium risk: keep an eye on this customer.")
        else:
            st.success("Low risk.")

# ----- Batch prediction -----
with tab_batch:
    st.write("Upload a CSV with these columns:")
    st.code(", ".join(REQUIRED_COLS))

    template = pd.DataFrame(
        [[8, 4, 3, 3, "Month-to-Month"], [36, 0, 0, 9, "Two Year"]], columns=REQUIRED_COLS
    )
    st.download_button(
        "Download template CSV", template.to_csv(index=False), "template.csv", "text/csv"
    )

    file = st.file_uploader("Upload CSV", type="csv")
    if file is not None:
        data = pd.read_csv(file)
        missing = [c for c in REQUIRED_COLS if c not in data.columns]
        bad_contract = set(data.get("contract_type", [])) - set(CONTRACT_MAP)

        if missing:
            st.error(f"Missing columns: {missing}")
        elif bad_contract:
            st.error(f"Invalid contract_type values: {sorted(bad_contract)}")
        else:
            result = predict(data[REQUIRED_COLS])
            st.dataframe(result, use_container_width=True)
            st.bar_chart(result["risk_level"].value_counts())
            st.download_button(
                "Download predictions",
                result.to_csv(index=False),
                "predictions.csv",
                "text/csv",
            )
