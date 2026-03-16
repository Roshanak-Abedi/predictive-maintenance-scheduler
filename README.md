# Predictive Maintenance Scheduler

This project predicts Remaining Useful Life (RUL) for turbofan engines using the NASA C-MAPSS dataset and turns those predictions into simple maintenance actions.

I built it as a practical end-to-end data science project rather than just a modeling notebook. The idea was to cover the full workflow: data loading, preprocessing, feature engineering, model training, prediction, storage in SQLite, and a small Streamlit dashboard for exploring results.

## Why this project

In maintenance planning, the hard part is usually not just building a model. It is turning model output into something a team can actually use.

For this project, the goal was:

- estimate engine RUL from historical sensor readings
- group predictions into risk levels
- generate a simple maintenance recommendation
- make the outputs easy to inspect in a lightweight dashboard

## Dataset

The project uses the NASA C-MAPSS turbofan engine degradation dataset.

Each row represents one engine at one operating cycle and includes:

- an engine ID
- the cycle number
- 3 operational settings
- 21 sensor values

The repository is set up to work with all four standard subsets:

- `FD001`
- `FD002`
- `FD003`
- `FD004`

The raw data files live in `data/`. They can be used directly from text files or loaded into a local SQLite database.

## Project structure

```text
predictive-maintenance-scheduler/
├── data/
├── notebooks/
│   └── data_exploration.ipynb
├── src/
│   ├── data_loader.py
│   ├── database.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── predict_rul.py
│   └── scheduler.py
├── dashboard/
│   └── app.py
├── tests/
├── requirements.txt
├── requirements-notebooks.txt
└── README.md
```

## What is in the project

`src/data_loader.py`

Loads the NASA text files, validates dataset subsets, and supports reading from SQLite.

`src/database.py`

Imports the raw files into SQLite and stores prediction outputs for later use.

`src/preprocessing.py`

Cleans the data, computes RUL for training rows, and scales sensor features.

`src/feature_engineering.py`

Builds rolling means, rolling standard deviations, sensor deltas, and cycle-based features.

`src/train_model.py`

Trains a Random Forest regressor, evaluates it, and saves model artifacts by subset.

`src/predict_rul.py`

Scores new engine histories and assigns a risk category to each engine.

`src/scheduler.py`

Maps predicted RUL into a simple maintenance action and recommended date.

`dashboard/app.py`

Shows predictions, risk levels, maintenance recommendations, model metrics, and sensor trends.

## Modeling approach

The current model is a `RandomForestRegressor`.

I kept the model choice simple on purpose. Random forests are easy to explain, work reasonably well on this kind of structured data, and make sense for a project where the focus is the full pipeline rather than squeezing out the last bit of accuracy.

Some of the modeling choices in this repo:

- engine-level train/test splitting to avoid leakage between cycles of the same engine
- sensor normalization before feature engineering
- rolling statistics and first differences to capture degradation trends
- separate support for scoring training or official test splits

## Risk rules

Predicted RUL is converted into three risk bands:

- `High Risk` if `RUL < 20`
- `Medium Risk` if `20 <= RUL < 50`
- `Low Risk` if `RUL >= 50`

Those risk bands are then translated into actions:

- `High Risk` -> inspect immediately
- `Medium Risk` -> schedule inspection within one week
- `Low Risk` -> routine monitoring

## SQLite support

One thing I wanted in the project was a small storage layer instead of relying only on flat files.

The project can load the NASA text files into:

- `data/predictive_maintenance.db`

That makes it easier to:

- reuse the dataset without reparsing text files every time
- save predictions and schedules
- drive the dashboard from a local database

## Dashboard

The Streamlit dashboard lets you:

- switch between `FD001` to `FD004`
- choose text-file or SQLite-backed data access
- score either the `train` or `test` split
- inspect engine-level predictions
- review maintenance recommendations
- explore sensor trends over time
- view saved model metrics and feature importance

## Screenshots

Here are a few views from the dashboard:

![Dashboard Overview](assets/dashboard-overview.png)

![Fleet Risk Mix](assets/fleet-risk-mix.png)

![Sensor Trend](assets/sensor-trend.png)

![Top Drivers](assets/top-drivers.png)

![Most At-Risk Engines](assets/most-at-risk-engines.png)

## Setup

### 1. Install the main dependencies

```bash
pip install -r requirements.txt
```

If you also want notebook support:

```bash
pip install -r requirements-notebooks.txt
```

### 2. Add the dataset

Put the NASA C-MAPSS files in:

```bash
data/
```

### 3. Load the raw files into SQLite

```bash
python src/database.py --subset all
```

### 4. Train a model

Example:

```bash
python src/train_model.py --subset FD001 --evaluate-official-test
```

If you want to train a different subset, just change `FD001` to `FD002`, `FD003`, or `FD004`.

### 5. Generate predictions

Example using the official test split:

```bash
python src/predict_rul.py --subset FD001 --split test --source sqlite --save-to-sqlite
```

### 6. Run the dashboard

```bash
python -m streamlit run dashboard/app.py
```

## Example output

Example prediction output:

| Engine ID | Predicted RUL | Risk Category |
| --- | ---: | --- |
| 18 | 12.4 | High Risk |
| 42 | 33.8 | Medium Risk |
| 76 | 82.1 | Low Risk |

Example schedule output:

| Engine ID | Action | Recommended Date |
| --- | --- | --- |
| 18 | Inspect immediately | 2026-03-16 |
| 42 | Schedule inspection within one week | 2026-03-23 |
| 76 | Routine monitoring | 2026-04-15 |

## Tests

Run the test suite with:

```bash
pytest
```

## Notes

- Model artifacts are stored per subset under `models/`
- The dashboard expects a trained model for the subset you select
- If you switch to a subset that has not been trained yet, the app will ask you to train it first

## Future improvements

There is still plenty of room to extend this:

- compare against gradient boosting or XGBoost-style models
- add proper sequence-based models
- store experiment results more formally
- add Docker support
- add CI for tests and linting

## Summary

This is a small but complete predictive maintenance project built around a real degradation dataset. It is meant to be practical, readable, and easy to extend rather than overly complicated.
