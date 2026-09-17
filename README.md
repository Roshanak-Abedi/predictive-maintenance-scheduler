# Predictive Maintenance Scheduler

This project develops and evaluates machine-learning approaches for Remaining Useful Life (RUL) prediction using the NASA C-MAPSS turbofan engine degradation dataset. It combines classical and temporal deep-learning models with uncertainty estimation, explainability, and risk-based maintenance decision support.

Random Forest, LSTM, and Transformer models are benchmarked on the official NASA test split. The operational Random Forest workflow additionally provides conformal uncertainty intervals, SHAP explanations, risk categorisation, and maintenance recommendations through a Streamlit dashboard.

The goal is to show a complete but readable predictive maintenance workflow: data loading, preprocessing, model training, uncertainty-aware prediction, scheduling, SQLite storage, testing, and a Streamlit dashboard.

## Dataset

The project uses the NASA C-MAPSS turbofan engine degradation dataset.

Each row represents one engine at one cycle and contains:

- engine ID
- cycle number
- 3 operating settings
- 21 sensor readings

The project supports the standard subsets:

- `FD001`
- `FD002`
- `FD003`
- `FD004`

Place the NASA text files in the `data/` folder.

## Project Structure

```text
predictive-maintenance-scheduler/
|-- assets/
|-- dashboard/
|   `-- app.py
|-- data/
|-- models/
|-- notebooks/
|-- src/
|   |-- data_loader.py
|   |-- database.py
|   |-- preprocessing.py
|   |-- feature_engineering.py
|   |-- train_model.py
|   |-- train_deep_model.py
|   |-- deep_models.py
|   |-- sequence_data.py
|   |-- evaluate_deep_model.py
|   |-- compare_models.py
|   |-- predict_rul.py
|   |-- scheduler.py
|   |-- explainability.py
|   `-- uncertainty.py
|-- tests/
|-- requirements.txt
|-- requirements-notebooks.txt
`-- README.md
```

The project benchmarks three RUL modelling approaches: a Random Forest baseline, an LSTM sequence model, and a Transformer sequence model. The LSTM and Transformer use a shared temporal sequence pipeline and are evaluated against the Random Forest on the official NASA test split. The Random Forest additionally supports the current uncertainty-aware maintenance workflow.

## Main Workflow

1. Load NASA C-MAPSS text files.
2. Clean the data and assign column names.
3. Compute RUL for training rows.
4. Build rolling sensor features.
5. Train a Random Forest RUL model.
6. Estimate uncertainty intervals using Random Forest tree quantiles with conformal calibration.
7. Convert predictions into risk categories.
8. Generate maintenance recommendations.
9. Explore results in Streamlit.

## Model

The operational decision-support model is a `RandomForestRegressor`.

Random Forest is retained as the operational decision-support model because it is:

- strong on tabular sensor data
- easier to explain than deep learning
- fast to train
- compatible with uncertainty and SHAP explainability workflows
- a good baseline for predictive maintenance projects

The LSTM and Transformer are temporal sequence models used for benchmarking. They are evaluated on the same official NASA test split, but the current uncertainty and SHAP explainability workflows are implemented for the Random Forest only.

## Model Results

FD001 official NASA test results:

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Random Forest | 20.339 | 27.489 |
| LSTM | 16.631 | 23.540 |
| Transformer | 16.946 | 23.665 |

The LSTM performed best in this run. The Random Forest remains the main operational model because it is simpler and supports the uncertainty-aware scheduling workflow.

The dashboard also shows Random Forest validation metrics from the internal engine-level split used during training. Those numbers are not the same as the table above because the table uses the official C-MAPSS test set and evaluates each test engine at its final available cycle.

## Uncertainty

The prediction output includes an estimated interval, not only a single RUL number.

Example:

```text
Engine 34
Predicted RUL: 4.8 cycles
Estimated interval: 0.7-10.5 cycles
Risk: High Risk
Uncertainty: Narrow
```

The interval is calculated using:

- predictions from individual Random Forest trees
- 5th and 95th percentile tree predictions
- split conformal calibration on held-out validation engines

The coverage numbers below are empirical checks from a saved FD001 run. They measure how often the true RUL was inside the predicted interval.

| Evaluation | Coverage | Mean Interval Width |
| --- | ---: | ---: |
| Validation engines | 95.0% | 5.7 cycles |
| Official test engines | 87.0% | 84.6 cycles |

The conformal target coverage is 90%. The official test coverage is slightly below that target, so the README reports it honestly rather than overstating the model.

## Explainability

The dashboard includes SHAP explanations for the Random Forest model.

SHAP is used because it can explain how each engineered input feature contributed to a specific Random Forest RUL prediction. This helps connect the model output to the sensor/features the model relied on.

There are two types of explanations:

- Global explanation: which features matter most across a group of engine predictions.
- Local explanation: which features pushed one selected engine's predicted RUL higher or lower.

In the dashboard, the global view is shown as a SHAP summary plot. Each dot represents one engine prediction. The horizontal position shows whether a feature pushed predicted RUL lower or higher, while the colour shows whether the feature value was low or high for that row.

For a real FD001 test prediction, Engine 34 had:

```text
Predicted RUL: 4.775 cycles
SHAP base value: 108.397
Base value + SHAP contributions: 4.775
Reconstruction difference: 0.0000000000
```

Top local SHAP contributors for Engine 34:

| Feature | SHAP Contribution | Direction |
| --- | ---: | --- |
| cycle_log | -50.977 | pushed predicted RUL lower |
| sensor_4_rolling_mean_5 | -21.435 | pushed predicted RUL lower |
| sensor_11_rolling_mean_5 | -14.434 | pushed predicted RUL lower |
| sensor_15_rolling_mean_5 | -11.267 | pushed predicted RUL lower |
| sensor_2_rolling_mean_5 | -2.465 | pushed predicted RUL lower |

Top global SHAP features from a 100-engine FD001 test sample:

| Feature | Mean Absolute SHAP |
| --- | ---: |
| cycle_log | 34.944 |
| sensor_4_rolling_mean_5 | 7.925 |
| sensor_15_rolling_mean_5 | 7.238 |
| sensor_11_rolling_mean_5 | 6.111 |
| sensor_9 | 3.976 |

SHAP and uncertainty answer different questions:

- SHAP explains why the Random Forest produced a prediction.
- The conformal interval estimates how uncertain that RUL prediction is.

Limitations:

- SHAP explains model behaviour, not physical causality.
- The C-MAPSS sensor names are kept as `sensor_1`, `sensor_2`, etc. because the dataset does not provide physical component names in this project.
- A high SHAP value means a feature strongly influenced the model prediction; it does not prove that feature caused degradation or failure.
- SHAP is currently implemented only for the Random Forest, not the LSTM or Transformer.

## Maintenance Logic

Risk levels are based on predicted RUL:

| Rule | Risk |
| --- | --- |
| RUL < 20 | High Risk |
| 20 <= RUL < 50 | Medium Risk |
| RUL >= 50 | Low Risk |

Actions:

| Risk | Recommendation |
| --- | --- |
| High Risk | Inspect immediately |
| Medium Risk | Schedule inspection within one week |
| Low Risk | Routine monitoring |

Uncertainty also affects the recommendation. Conceptually, if two engines both have predicted RUL near 25 cycles, the engine with a wider interval should be treated with more caution because the model is less certain.

## Dashboard

The Streamlit dashboard shows:

- selected engine RUL prediction
- estimated RUL interval
- risk category
- maintenance action
- local SHAP explanation for the selected engine
- global SHAP summary plot
- fleet risk distribution
- most at-risk engines
- sensor trends

## Screenshots

Dashboard overview:

![Dashboard Overview](assets/dashboard-overview.png)

Fleet risk distribution:

![Fleet Risk Mix](assets/fleet-risk-mix.png)

Local SHAP explanation:

![Local SHAP Explanation](assets/shap-local-explanation.png)

Global SHAP summary:

![Global SHAP Summary](assets/shap-global-importance.png)

Sensor trend:

![Sensor Trend](assets/sensor-trend.png)

Most at-risk engines:

![Most At-Risk Engines](assets/most-at-risk-engines.png)

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

If you want notebook support:

```bash
pip install -r requirements-notebooks.txt
```

## How To Run

Load the dataset into SQLite:

```bash
python src/database.py --subset all
```

Train the main model:

```bash
python src/train_model.py --subset FD001 --source text --evaluate-official-test
```

Generate predictions and a maintenance schedule:

```bash
python src/predict_rul.py --subset FD001 --split test --source text --save-to-sqlite
```

Run the dashboard:

```bash
python -m streamlit run dashboard/app.py
```

Run tests:

```bash
pytest
```

## Temporal Model Benchmarking

Train the LSTM:

```bash
python src/train_deep_model.py --model lstm --subset FD001 --source text --sequence-length 30 --max-epochs 30
```

Train the Transformer:

```bash
python src/train_deep_model.py --model transformer --subset FD001 --source text --sequence-length 30 --max-epochs 30
```

Compare saved models:

```bash
python src/compare_models.py --subset FD001 --source text
```

## Example Output

Prediction output from the saved FD001 test run:

| Engine ID | Predicted RUL | Estimated Interval | Risk | Uncertainty |
| --- | ---: | ---: | --- | --- |
| 34 | 4.8 | 0.7-10.5 | High Risk | Narrow |
| 92 | 15.3 | 6.5-27.9 | High Risk | Moderate |
| 42 | 22.0 | 9.5-37.5 | Medium Risk | Moderate |

Schedule output from the same saved run:

| Engine ID | Action | Decision Note |
| --- | --- | --- |
| 34 | Inspect immediately | Narrow interval; stronger evidence for this risk level |
| 42 | Schedule inspection within one week | Moderate interval; use prediction with normal operational review |

## Notes

- Raw NASA `.txt` files and local SQLite databases are ignored by Git.
- Model artifacts are saved under `models/`.
- The dashboard expects a trained model for the selected subset.
- This is a portfolio project, not a certified maintenance system.
