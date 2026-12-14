from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

def generate_dataset(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    temperature = rng.normal(70, 12, n_samples).clip(30, 125)
    vibration = rng.gamma(2.0, 1.1, n_samples).clip(0.05, 12)
    rpm = rng.normal(1500, 220, n_samples).clip(500, 2600)
    pressure = rng.normal(5.5, 1.0, n_samples).clip(1.5, 10)
    operating_hours = rng.uniform(50, 12000, n_samples)

    # A transparent synthetic risk mechanism with noise.
    risk_score = (
        0.045 * (temperature - 70)
        + 0.75 * (vibration - 2.2)
        + 0.0015 * (rpm - 1500)
        + 0.55 * (pressure - 5.5)
        + 0.00016 * (operating_hours - 5000)
        + rng.normal(0, 1.5, n_samples)
    )
    probability = 1 / (1 + np.exp(-risk_score))
    failure = rng.binomial(1, probability)

    return pd.DataFrame({
        "temperature_c": temperature.round(2),
        "vibration_mm_s": vibration.round(3),
        "rpm": rpm.round(1),
        "pressure_bar": pressure.round(2),
        "operating_hours": operating_hours.round(1),
        "failure_risk": failure,
    })

if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    df = generate_dataset()
    output = DATA_DIR / "machine_sensor_data.csv"
    df.to_csv(output, index=False)
    print(f"Saved {len(df):,} rows to {output}")
    print(df["failure_risk"].value_counts(normalize=True).rename("proportion"))
