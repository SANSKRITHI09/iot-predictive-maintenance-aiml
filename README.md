# IoT Predictive Maintenance using Machine Learning

A beginner-friendly end-to-end AI/ML project that predicts whether an industrial machine is likely to fail from sensor readings.

## Problem statement
Unexpected machine failures cause downtime and maintenance costs. This project uses temperature, vibration, rotational speed, pressure, and operating hours to estimate machine-failure risk before a breakdown.

## Features
- Reproducible synthetic sensor dataset (no private or proprietary data)
- Data validation and preprocessing with pandas and scikit-learn
- Random Forest classifier with a train/test split
- Evaluation using accuracy, precision, recall, F1-score, and confusion matrix
- Streamlit dashboard for interactive predictions
- Saved model pipeline and a simple prediction script

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Streamlit, joblib.

## Quick start
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
streamlit run app.py
```

The dashboard trains nothing at runtime; it loads `models/maintenance_model.joblib`.
Run `python src/train.py` again after changing the dataset or training code.

## Dataset
`data/machine_sensor_data.csv` is generated locally by `src/generate_data.py` and is not committed to the repository. Run the generator before training to create 5,000 rows of simulated sensor readings with a binary target:
- `0`: no failure event in the simulated observation window
- `1`: failure-risk event

This is demonstration data, not a validated industrial safety system.

## Model evaluation
The training script prints a classification report and confusion matrix. Do not quote a metric in a resume until you run the project and use the actual output from your environment.

## Project structure
```text
.
├── app.py
├── data/
├── models/
├── src/
│   ├── generate_data.py
│   ├── predict.py
│   └── train.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

## Limitations and next steps
- Data is synthetic; validate on real, correctly labelled machine telemetry before operational use.
- A production system should monitor drift, calibrate probabilities, log predictions, and involve maintenance experts.
- Future work: time-series features, anomaly detection, MQTT/ESP32 ingestion, and model explainability with SHAP.
