"""
Lung Cancer Risk Prediction - Streamlit Web App
Run locally:  streamlit run app.py
Deploy free:  push this folder to GitHub -> deploy on share.streamlit.io
"""

import streamlit as st
import pandas as pd
import joblib
import os

FEATURE_COLUMNS = [
    "AGE", "GENDER", "AREA_TYPE", "FAMILY_HISTORY", "SMOKING",
    "ALCOHOL_CONSUMING", "CHRONIC_DISEASE", "FATIGUE", "ALLERGY",
    "WHEEZING", "COUGHING", "SHORTNESS_OF_BREATH", "CHEST_PAIN",
    "AIR_POLLUTION_EXPOSURE",
]

st.set_page_config(page_title="Lung Cancer Risk Predictor", page_icon="🫁", layout="centered")


@st.cache_resource
def load_model():
    base = os.path.dirname(__file__)
    model = joblib.load(os.path.join(base, "lung_cancer_model.pkl"))
    scaler = joblib.load(os.path.join(base, "lung_cancer_scaler.pkl"))
    return model, scaler


model, scaler = load_model()

st.title("🫁 Lung Cancer Risk Predictor")
st.caption(
    "Educational demo built with Logistic Regression (supervised ML). "
    "This is **not** a medical diagnostic tool — always consult a doctor."
)

st.divider()
st.subheader("Patient Details")

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 1, 100, 45)
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
    area_type = st.radio("Area", ["City", "Village"], horizontal=True)
    family_history = st.checkbox("Family history of cancer")
    smoking = st.checkbox("Smokes / has smoked")
    alcohol = st.checkbox("Consumes alcohol")
    chronic_disease = st.checkbox("Has a chronic disease (asthma, TB, etc.)")
    air_pollution = st.checkbox("High air pollution exposure")

with col2:
    st.markdown("**Symptoms**")
    fatigue = st.checkbox("Fatigue")
    allergy = st.checkbox("Allergy")
    wheezing = st.checkbox("Wheezing")
    coughing = st.checkbox("Persistent coughing")
    breath = st.checkbox("Shortness of breath")
    chest_pain = st.checkbox("Chest pain")

st.divider()

if st.button("🔍 Check Risk", type="primary", use_container_width=True):
    patient = {
        "AGE": age,
        "GENDER": 1 if gender == "Male" else 0,
        "AREA_TYPE": 1 if area_type == "City" else 0,
        "FAMILY_HISTORY": int(family_history),
        "SMOKING": int(smoking),
        "ALCOHOL_CONSUMING": int(alcohol),
        "CHRONIC_DISEASE": int(chronic_disease),
        "FATIGUE": int(fatigue),
        "ALLERGY": int(allergy),
        "WHEEZING": int(wheezing),
        "COUGHING": int(coughing),
        "SHORTNESS_OF_BREATH": int(breath),
        "CHEST_PAIN": int(chest_pain),
        "AIR_POLLUTION_EXPOSURE": int(air_pollution),
    }

    row = pd.DataFrame([patient])[FEATURE_COLUMNS]
    row_scaled = scaler.transform(row)
    prob = model.predict_proba(row_scaled)[0][1]

    st.subheader("Result")
    if prob >= 0.5:
        st.error(f"⚠️ HIGH RISK — Estimated probability: {prob * 100:.1f}%")
        st.write("Please consult a pulmonologist / doctor for proper screening.")
    else:
        st.success(f"✅ LOW RISK — Estimated probability: {prob * 100:.1f}%")
        st.write("Low estimated risk, but keep monitoring your health regularly.")

    st.progress(min(int(prob * 100), 100))
    st.caption(
        "⚠️ Disclaimer: This tool uses a demo model trained on synthetic data "
        "and is for educational purposes only. It does not replace professional "
        "medical diagnosis."
    )

st.divider()
with st.expander("ℹ️ About this app"):
    st.write(
        "This app uses **Logistic Regression**, a supervised machine learning "
        "algorithm, trained on patient features such as age, family history, "
        "smoking, area type (city/village), and common symptoms to estimate "
        "lung cancer risk. To improve accuracy, retrain `train_model.py` on a "
        "real, verified clinical dataset instead of the bundled synthetic data."
    )
