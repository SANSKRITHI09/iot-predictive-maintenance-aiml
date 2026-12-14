from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "maintenance_model.joblib"

def predict_failure_risk(temperature_c, vibration_mm_s, rpm, pressure_bar, operating_hours):
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run data generation and training first.")
    bundle = joblib.load(MODEL_PATH)
    row = pd.DataFrame([{
        "temperature_c": temperature_c,
        "vibration_mm_s": vibration_mm_s,
        "rpm": rpm,
        "pressure_bar": pressure_bar,
        "operating_hours": operating_hours,
    }], columns=bundle["features"])
    probability = float(bundle["pipeline"].predict_proba(row)[0, 1])
    return {"failure_probability": probability, "prediction": int(probability >= 0.5)}

if __name__ == "__main__":
    result = predict_failure_risk(92, 5.5, 1700, 6.2, 9000)
    print(result)
