from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "maintenance_model.joblib"

st.set_page_config(page_title="Machine Health Monitor", page_icon="⚙️", layout="centered")
st.title("⚙️ IoT Predictive Maintenance")
st.write("Estimate machine failure risk from sensor readings using a Random Forest model.")
st.caption("Educational demo using synthetic data — not for safety-critical decisions.")

if not MODEL_PATH.exists():
    st.warning("Model not found. In the project folder, run `python src/generate_data.py` and `python src/train.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
st.subheader("Enter current sensor readings")
c1, c2 = st.columns(2)
with c1:
    temperature = st.slider("Temperature (°C)", 30.0, 125.0, 75.0)
    vibration = st.slider("Vibration (mm/s)", 0.05, 12.0, 2.5)
    rpm = st.slider("Rotational speed (RPM)", 500.0, 2600.0, 1500.0)
with c2:
    pressure = st.slider("Pressure (bar)", 1.5, 10.0, 5.5)
    hours = st.slider("Operating hours", 50.0, 12000.0, 5000.0)

if st.button("Predict machine health", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "temperature_c": temperature,
        "vibration_mm_s": vibration,
        "rpm": rpm,
        "pressure_bar": pressure,
        "operating_hours": hours,
    }], columns=bundle["features"])
    probability = float(pipeline.predict_proba(row)[0, 1])
    st.metric("Estimated failure probability", f"{probability:.1%}")
    if probability >= 0.5:
        st.error("Higher estimated risk — schedule an inspection.")
    elif probability >= 0.25:
        st.warning("Moderate estimated risk — monitor sensor trends.")
    else:
        st.success("Lower estimated risk under this demo model.")
    st.progress(probability)
