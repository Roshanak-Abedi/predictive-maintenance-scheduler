from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from compare_models import build_comparison_table
from data_loader import DEFAULT_DATABASE_PATH, SENSOR_COLUMNS, SUBSETS, load_subset_frame
from explainability import (
    build_rf_scoring_features,
    global_shap_importance,
    load_rf_explainability_assets,
    local_engine_explanation,
    make_summary_plot,
    make_tree_explainer,
    make_waterfall_plot,
)
from predict_rul import predict_latest_rul
from scheduler import generate_schedule


DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
DATABASE_PATH = DEFAULT_DATABASE_PATH


@st.cache_data
def load_dashboard_data(dataset_source: str, subset: str, dataset_split: str):
    source_df = load_subset_frame(
        subset=subset,
        split=dataset_split,
        source=dataset_source,
        data_dir=DATA_DIR,
        database_path=DATABASE_PATH,
    )
    predictions = predict_latest_rul(source_df, subset=subset, models_dir=MODELS_DIR)
    schedule = generate_schedule(predictions)
    return source_df, predictions, schedule


@st.cache_data
def load_optional_artifacts(subset: str):
    metadata_path = MODELS_DIR / subset / "training_metadata.json"

    metadata = None
    if metadata_path.exists():
        metadata = pd.read_json(metadata_path, typ="series")

    return metadata


@st.cache_data
def load_model_comparison(subset: str, source: str):
    try:
        comparison = build_comparison_table(
            subset=subset,
            source=source,
            data_dir=DATA_DIR,
            database_path=DATABASE_PATH,
            models_dir=MODELS_DIR,
            batch_size=256,
        )
    except Exception as error:
        return None, str(error)

    for column in ["MAE", "RMSE"]:
        comparison[column] = comparison[column].apply(
            lambda value: round(value, 3) if isinstance(value, float) else value
        )
    return comparison, None


def show_matplotlib_figure(figure, caption: str):
    st.pyplot(figure, width="stretch", clear_figure=True)
    st.caption(caption)
    plt.close(figure)



@st.cache_resource
def load_shap_assets(subset: str):
    model, scaler, feature_columns = load_rf_explainability_assets(
        subset=subset,
        models_dir=MODELS_DIR,
    )
    explainer = make_tree_explainer(model)
    return model, scaler, feature_columns, explainer


@st.cache_data
def load_shap_feature_data(dataset_source: str, subset: str, dataset_split: str):
    source_df = load_subset_frame(
        subset=subset,
        split=dataset_split,
        source=dataset_source,
        data_dir=DATA_DIR,
        database_path=DATABASE_PATH,
    )
    _, scaler, feature_columns = load_rf_explainability_assets(
        subset=subset,
        models_dir=MODELS_DIR,
    )
    return build_rf_scoring_features(source_df, scaler, feature_columns)


st.set_page_config(page_title="Predictive Maintenance Scheduler", layout="wide")
st.title("Predictive Maintenance Scheduler")
st.caption("Estimate engine life, flag risk, and turn that into a simple maintenance plan.")

selected_subset = st.sidebar.selectbox("Dataset", options=SUBSETS, index=0)
selected_source = st.sidebar.radio("Source", options=["text", "sqlite"], index=0)
selected_split = st.sidebar.radio("Split", options=["train", "test"], index=1)

try:
    source_df, predictions_df, schedule_df = load_dashboard_data(
        selected_source, selected_subset, selected_split
    )
    training_metadata = load_optional_artifacts(selected_subset)
except FileNotFoundError:
    dataset_files = [
        DATA_DIR / f"train_{selected_subset}.txt",
        DATA_DIR / f"test_{selected_subset}.txt",
        DATA_DIR / f"RUL_{selected_subset}.txt",
    ]
    subset_model_path = MODELS_DIR / selected_subset / "random_forest_rul.joblib"

    if not all(path.exists() for path in dataset_files) and selected_source == "text":
        st.error(f"Dataset files for {selected_subset} were not found in `data/`.")
    elif selected_source == "sqlite" and not DATABASE_PATH.exists():
        st.error("SQLite database not found. Run `python src/database.py --subset all` first.")
    elif not subset_model_path.exists():
        st.error(
            f"Model artifacts for {selected_subset} were not found. Run "
            f"`python src/train_model.py --subset {selected_subset} --evaluate-official-test` first."
        )
    else:
        st.error("A required file is missing. Check the dataset, SQLite database, or trained model artifacts.")
    st.stop()
except Exception as error:
    st.error("Model assets were not found or could not be loaded. Train the selected subset first.")
    st.exception(error)
    st.stop()

selected_engine = st.sidebar.selectbox(
    "Engine", options=predictions_df["engine_id"].sort_values().tolist()
)
engine_prediction = predictions_df.loc[predictions_df["engine_id"] == selected_engine].iloc[0]
engine_schedule = schedule_df.loc[schedule_df["engine_id"] == selected_engine].iloc[0]
engine_history = source_df.loc[source_df["engine_id"] == selected_engine].copy()

summary_columns = st.columns(4 if "rul_lower" in predictions_df.columns else 3)
col1, col2, col3 = summary_columns[:3]
col1.metric("Predicted RUL", f"{engine_prediction['predicted_rul']:.1f} cycles")
col2.metric("Risk", engine_prediction["risk_category"])
col3.metric("Next Step", engine_schedule["recommended_action"])
if "rul_lower" in predictions_df.columns:
    summary_columns[3].metric(
        "Estimated Interval",
        f"{engine_prediction['rul_lower']:.1f}-{engine_prediction['rul_upper']:.1f}",
    )
st.caption(f"Showing `{selected_split}` data from `{selected_source}` for `{selected_subset}`.")
if "decision_note" in engine_schedule:
    st.info(engine_schedule["decision_note"])

st.subheader("Recommended Actions")
st.dataframe(
    schedule_df.rename(
        columns={
            "engine_id": "Engine ID",
            "predicted_rul": "Predicted RUL",
            "risk_category": "Risk Category",
            "recommended_action": "Action",
            "recommended_date": "Recommended Date",
        }
    ),
    width="stretch",
)

st.subheader("Fleet Risk Mix")
risk_counts = predictions_df["risk_category"].value_counts().rename_axis("risk_category").reset_index(name="count")
st.plotly_chart(
    px.bar(
        risk_counts,
        x="risk_category",
        y="count",
        color="risk_category",
        category_orders={"risk_category": ["High Risk", "Medium Risk", "Low Risk"]},
        color_discrete_map={
            "High Risk": "#d62728",
            "Medium Risk": "#ffb000",
            "Low Risk": "#2ca02c",
        },
        title="Engines by Risk",
    ),
    width="stretch",
)

if training_metadata is not None:
    st.subheader("Model Snapshot")
    cycle_metrics = training_metadata["metrics"]["cycle_level"]
    latest_metrics = training_metadata["metrics"]["latest_cycle"]
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("RF validation MAE, all cycles", f"{cycle_metrics['mae']:.2f}")
    metric_col2.metric("RF validation MAE, latest cycle", f"{latest_metrics['mae']:.2f}")
    metric_col3.metric("RF validation R2, all cycles", f"{cycle_metrics['r2']:.2f}")
    st.caption(
        "These Random Forest metrics come from the internal engine-level validation split. "
        "The comparison table below uses the official C-MAPSS test set, scored on each test engine's final cycle."
    )
    if "uncertainty" in training_metadata["metrics"]:
        uncertainty_metrics = training_metadata["metrics"]["uncertainty"]
        st.caption(
            "Uncertainty: split conformal interval with "
            f"{uncertainty_metrics['target_coverage']:.0%} target coverage and "
            f"{uncertainty_metrics['calibration_coverage']:.0%} empirical validation coverage."
        )
    st.caption(f"Subset: {training_metadata['subset']} | Source: {training_metadata['source']}")

comparison_df, comparison_error = load_model_comparison(selected_subset, selected_source)
st.subheader("Model Comparison")
if comparison_df is not None:
    st.dataframe(comparison_df, width="stretch", hide_index=True)
    st.caption(
        "Official C-MAPSS test metrics for available saved models, evaluated on the final cycle "
        "of each test engine. Lower MAE/RMSE is better."
    )
else:
    st.caption(f"Model comparison is not available yet: {comparison_error}")

st.subheader("Why Did The Random Forest Predict This RUL?")
st.caption(
    "SHAP explains how each engineered feature contributed to the Random Forest prediction. "
    "It is separate from the uncertainty interval and does not prove physical causality."
)
try:
    shap_model, _, _, shap_explainer = load_shap_assets(selected_subset)
    shap_scoring_df, shap_feature_matrix = load_shap_feature_data(
        selected_source,
        selected_subset,
        selected_split,
    )
    local_explanation = local_engine_explanation(
        shap_model,
        shap_explainer,
        shap_scoring_df,
        shap_feature_matrix,
        engine_id=int(selected_engine),
    )
    top_local = local_explanation.contributions.head(10).copy()
    top_local["feature_value"] = top_local["feature_value"].round(4)
    top_local["shap_value"] = top_local["shap_value"].round(4)
    st.dataframe(
        top_local[["feature", "feature_value", "shap_value", "direction"]].rename(
            columns={
                "feature": "Feature",
                "feature_value": "Feature Value",
                "shap_value": "SHAP Contribution",
                "direction": "Direction",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.markdown("**Local SHAP Waterfall**")
    st.caption(
        "This plot starts from the Random Forest average prediction and shows how the selected "
        "engine's features push the predicted RUL lower or higher."
    )
    waterfall_fig = make_waterfall_plot(local_explanation, max_display=10)
    show_matplotlib_figure(waterfall_fig, "Local SHAP waterfall")

    _, shap_values, shap_sample = global_shap_importance(
        shap_explainer,
        shap_feature_matrix,
        max_rows=100,
    )
    st.subheader("Global SHAP Summary")
    st.caption(
        "Each dot is one engine. The x-axis shows whether a feature pushed predicted RUL lower "
        "or higher, and the colour shows whether that feature value was low or high."
    )
    summary_fig = make_summary_plot(shap_values, shap_sample, max_display=8, plot_size=(8.5, 4.5))
    show_matplotlib_figure(summary_fig, "Global SHAP summary")
except ImportError as error:
    st.info(str(error))
except Exception as error:
    st.warning(f"SHAP explanation is not available for this selection: {error}")

st.subheader("Sensor Trend")
sensor_choice = st.selectbox("Sensor", SENSOR_COLUMNS, index=10)
sensor_chart = px.line(
    engine_history,
    x="cycle",
    y=sensor_choice,
    title=f"{sensor_choice} Trend for Engine {selected_engine}",
    markers=True,
)
sensor_chart.update_layout(xaxis_title="Cycle", yaxis_title="Sensor Value")
st.plotly_chart(sensor_chart, width="stretch")

st.subheader("Most At-Risk Engines")
st.dataframe(predictions_df.head(10), width="stretch")
