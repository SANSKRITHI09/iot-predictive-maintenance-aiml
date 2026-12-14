from src.generate_data import generate_dataset

def test_generated_data_schema_and_labels():
    df = generate_dataset(n_samples=250, random_state=7)
    assert len(df) == 250
    assert {"temperature_c", "vibration_mm_s", "rpm", "pressure_bar",
            "operating_hours", "failure_risk"}.issubset(df.columns)
    assert set(df["failure_risk"].unique()).issubset({0, 1})
    assert df.isna().sum().sum() == 0
