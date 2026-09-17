# Predictive Maintenance Scheduler

This project predicts the Remaining Useful Life (RUL) of turbofan engines using the NASA C-MAPSS dataset. It turns sensor data into three practical outputs:

- an estimated RUL value
- a risk category
- a maintenance recommendation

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
|   |-- predict_rul.py
|   |-- scheduler.py
|   `-- uncertainty.py
|-- tests/
|-- requirements.txt
|-- requirements-notebooks.txt
`-- README.md
```

The repository also includes optional deep-learning experiment scripts for LSTM and Transformer sequence models. The main project workflow stays focused on the Random Forest model because it is simple, fast, explainable, and works well for this use case.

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

The main model is a `RandomForestRegressor`.

I chose Random Forest because it is:

- strong on tabular sensor data
- easier to explain than deep learning
- fast to train
- useful for feature importance
- a good baseline for predictive maintenance projects

The project also includes optional LSTM and Transformer experiments for comparison, but they are not required to run the main application.

## Model Results

FD001 official NASA test results:

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Random Forest | 20.339 | 27.489 |
| LSTM | 16.631 | 23.540 |
| Transformer | 16.946 | 23.665 |

The LSTM performed best in this run. The Random Forest remains the main operational model because it is simpler and supports the uncertainty-aware scheduling workflow.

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

For FD001:

| Evaluation | Coverage | Mean Interval Width |
| --- | ---: | ---: |
| Validation engines | 95.0% | 5.7 cycles |
| Official test engines | 87.0% | 84.6 cycles |

The target coverage is 90%. The official test coverage is slightly below that, so the README reports it honestly rather than overstating the model.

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

Uncertainty also affects the recommendation. If two engines both have predicted RUL near 25 cycles, the engine with a wider interval should be treated with more caution because the model is less certain.

## Dashboard

The Streamlit dashboard shows:

- selected engine RUL prediction
- estimated RUL interval
- risk category
- maintenance action
- fleet risk distribution
- most at-risk engines
- sensor trends
- feature importance

## Screenshots

![Dashboard Overview](assets/dashboard-overview.png)

![Fleet Risk Mix](assets/fleet-risk-mix.png)

![Sensor Trend](assets/sensor-trend.png)

![Top Drivers](assets/top-drivers.png)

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

## Optional Deep Learning Experiments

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

Prediction output:

| Engine ID | Predicted RUL | Estimated Interval | Risk | Uncertainty |
| --- | ---: | ---: | --- | --- |
| 34 | 4.8 | 0.7-10.5 | High Risk | Narrow |
| 92 | 15.3 | 6.5-27.9 | High Risk | Moderate |
| 42 | 33.8 | 10.0-79.0 | Medium Risk | Wide |

Schedule output:

| Engine ID | Action | Decision Note |
| --- | --- | --- |
| 34 | Inspect immediately | Narrow interval; stronger evidence for this risk level |
| 42 | Schedule inspection within one week | Wide interval; inspect or increase monitoring to reduce uncertainty |

## Notes

- Raw NASA `.txt` files and local SQLite databases are ignored by Git.
- Model artifacts are saved under `models/`.
- The dashboard expects a trained model for the selected subset.
- This is a portfolio project, not a certified maintenance system.
