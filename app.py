from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "outputs" / "showcase"
FIGURE_DIR = ROOT / "outputs" / "figures"

MODEL_PATH = MODEL_DIR / "variety_aware_extra_trees.joblib"
DATA_PATH = DATA_DIR / "modeling_raw_intensity.csv"
PREDICTIONS_PATH = ROOT / "outputs" / "modeling" / "final_physical_fruit_predictions.csv"
IMPORTANCE_PATH = ROOT / "outputs" / "modeling" / "final_spectral_feature_importance.csv"

CHANNELS = [
    ("A", 410), ("B", 435), ("C", 460), ("D", 485), ("E", 510),
    ("F", 535), ("G", 560), ("H", 585), ("R", 610), ("I", 645),
    ("S", 680), ("J", 705), ("T", 730), ("U", 760), ("V", 810),
    ("W", 860), ("K", 900), ("L", 940)
]

st.set_page_config(
    page_title="Fruit Sweetness Predictor",
    page_icon="🍈",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_predictions():
    return pd.read_csv(PREDICTIONS_PATH)


@st.cache_data
def load_importance():
    return pd.read_csv(IMPORTANCE_PATH)


def predict_brix(artifact, fruit_type, variety, readings):
    row = {
        "fruit_type": fruit_type,
        "harmonised_variety": variety,
    }

    for channel, _ in CHANNELS:
        row[f"mean_{channel}"] = float(readings[channel])

    features = pd.DataFrame([row])
    features = features[
        artifact["categorical_columns"] + artifact["spectral_columns"]
    ]

    residual = float(artifact["model"].predict(features)[0])

    baseline = artifact["variety_means"].get(
        variety,
        artifact["fruit_type_means"].get(
            fruit_type,
            artifact["overall_mean"]
        )
    )

    return float(baseline + residual), float(baseline), residual


def metric_card(label, value, help_text=None):
    st.metric(label, value, help=help_text)


required_paths = [
    MODEL_PATH,
    DATA_PATH,
    PREDICTIONS_PATH,
    IMPORTANCE_PATH,
]

missing_paths = [path for path in required_paths if not path.exists()]

if missing_paths:
    st.error("Some project files are missing. Run the application from the project root and check these paths:")
    for path in missing_paths:
        st.code(str(path.relative_to(ROOT)))
    st.stop()

artifact = load_model()
data = load_data()
predictions = load_predictions()
importance = load_importance()

st.title("🍈 Fruit Sweetness Predictor")
st.caption("Industrial Placement Project | Using light readings to estimate the sweetness of guavas and mangoes")

st.markdown(
    """
    This app brings the project together. You can explore the fruit data, compare the models, see how well the predictions work, and try a prediction of your own.
    """
)

tab_overview, tab_data, tab_results, tab_diagnostics, tab_predict = st.tabs(
    [
        "About the Project",
        "Explore the Data",
        "Model results",
        "Prediction Checks",
        "Try a Prediction",
    ]
)

with tab_overview:
    st.header("What is this project about?")
    st.write(
        "The aim is to estimate how sweet a fruit is using readings taken at 18 different light wavelengths. The project uses guavas and mangoes. We also check whether these readings can do better than simply using the average sweetness for a fruit type or variety."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Fruit samples", f"{len(data):,}")
    with c2:
        metric_card("Individual fruits", f"{data['fruit_group_id'].nunique():,}")
    with c3:
        metric_card("Light wavelengths", "18")
    with c4:
        metric_card("Fruit types", f"{data['fruit_type'].nunique()}")

    st.subheader("What we did")
    st.markdown(
        """
        1. Check the original measurement files for errors.
        2. Combine repeated readings for each fruit sample.
        3. Match samples with the available white-reference readings.
        4. Prepare the light readings for analysis.
        5. Compare different ways of predicting fruit sweetness, keeping readings from the same fruit together during testing.
        6. Check where the model works well and where its predictions are less accurate.
        """
    )

    st.info(
        "Our main model uses the fruit type, its variety and all 18 light readings. It does not rely on light readings alone."
    )

with tab_data:
    st.header("Explore the fruit data")

    fruit_types = ["All"] + sorted(data["fruit_type"].dropna().unique().tolist())
    selected_type = st.selectbox("Show fruit type", fruit_types)

    filtered = data.copy()
    if selected_type != "All":
        filtered = filtered[filtered["fruit_type"] == selected_type]

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Samples shown", f"{len(filtered):,}")
    with c2:
        metric_card("Individual fruits", f"{filtered['fruit_group_id'].nunique():,}")
    with c3:
        metric_card(
            "Sweetness range (°Brix)",
            f"{filtered['brix_value'].min():.2f}–{filtered['brix_value'].max():.2f}"
        )

    st.subheader("Samples by variety")
    variety_counts = (
        filtered.groupby("harmonised_variety")
        .agg(
            subsamples=("brix_value", "size"),
            physical_fruits=("fruit_group_id", "nunique"),
            mean_brix=("brix_value", "mean")
        )
        .reset_index()
        .sort_values("subsamples", ascending=False)
    )
    st.dataframe(variety_counts, use_container_width=True, hide_index=True)

    st.subheader("How sweet are the samples?")
    st.bar_chart(
        filtered.groupby(
            pd.cut(
                filtered["brix_value"],
                bins=[0, 10, 15, 20, 25, np.inf],
                labels=["Below 10", "10–15", "15–20", "20–25", "25+"],
                right=False
            ),
            observed=False
        ).size().rename("Fruit samples")
    )

    st.subheader("Example fruit samples")
    display_columns = [
        "fruit_type", "fruit_group_id", "harmonised_variety",
        "brix_value", "n_readings"
    ]
    st.dataframe(
        filtered[display_columns].head(30),
        use_container_width=True,
        hide_index=True
    )

with tab_results:
    st.header("How well does the model work?")
    st.write(
        "These results come from a five-part test. In each part, all samples from the same physical fruit were kept together. We then combined the predictions for each fruit before calculating the scores. This gives a fairer idea of how the model may perform on a new fruit."
    )

    results = pd.DataFrame(
        [
            ["Overall average", 5.443, 4.033, -0.004, 213],
            ["Fruit-type average", 3.179, 2.520, 0.658, 213],
            ["Variety average", 1.834, 1.379, 0.886, 213],
            ["PLS model", 3.261, 2.510, 0.640, 213],
            ["Extra Trees model", 2.928, 2.092, 0.710, 213],
            ["Variety-aware Extra Trees (main model)", 1.701, 1.312, 0.902, 213],
        ],
        columns=["Model", "RMSE (°Brix)", "MAE (°Brix)", "R²", "Fruits"]
    )

    st.dataframe(
        results.style.format({
            "RMSE (°Brix)": "{:.3f}",
            "MAE (°Brix)": "{:.3f}",
            "R²": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True
    )

    st.success(
        "Our best result came from the variety-aware Extra Trees model. Its average prediction error was about 1.70 °Brix across 213 individual fruits."
    )

    st.subheader("Results for guavas and mangoes")
    fruit_results = pd.DataFrame(
        [
            ["Guava", 160, 1.599, 1.216, 1.428, 1.113],
            ["Mango", 53, 2.408, 1.871, 2.338, 1.912],
        ],
        columns=[
            "Fruit type", "Fruits", "Baseline RMSE", "Baseline MAE",
            "Model RMSE", "Model MAE"
        ]
    )
    st.dataframe(fruit_results, use_container_width=True, hide_index=True)
    st.caption(
        "For mangoes, the model reduced the overall squared error, but the average absolute error was slightly higher than the variety-average baseline."
    )

    #st.subheader("How the final model was prepared")
    #st.write(
    #    "The demo model was trained using all 442 samples from 213 individual fruits. We chose its settings using a separate four-part test, keeping samples from the same fruit together."
    #)
    #st.json(artifact["best_parameters"])
    #st.write(
    #    f"Model tuning score: "
    #    f"{artifact['inner_cv_rmse']:.4f} °Brix"
    #)
    #st.caption(
    #    "This score is only used while choosing the model settings. The five-part test score shown above is a better measure of how the model may perform on fruits it has not seen before."
    #)

with tab_diagnostics:
    st.header("Checking the predictions")

    figure_files = [
        ("Measured sweetness vs model estimate", "actual_vs_predicted_brix.png"),
        ("How far off were the predictions?", "prediction_error_distribution.png"),
        ("Prediction error at different sweetness levels", "rmse_by_brix_range.png"),
        ("Which light readings mattered most?", "spectral_feature_importance.png"),
    ]

    for title, filename in figure_files:
        path = FIGURE_DIR / filename
        if path.exists():
            st.subheader(title)
            st.image(str(path), use_container_width=True)
        else:
            st.warning(f"Figure not found: {filename}")

    st.subheader("Light readings used most by the model")
    importance_summary = (
        importance.groupby("channel")["mean_importance"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )
    st.dataframe(importance_summary, use_container_width=True, hide_index=True)

    st.caption(
        "This shows which light readings the model relied on most. It does not prove that a particular wavelength causes fruit sweetness."
    )

    st.subheader("What these results tell us")
    st.markdown(
        """
        - The model had a lower error than the variety-average baseline in all five sweetness ranges.
        - Most predictions were reasonably close, although some were too high or too low.
        - Readings at 680, 730 and 760 nm were often among the most useful to the model.
        - Results are less reliable for varieties with very few fruits in the dataset.
        - Differences in devices and reference readings may affect the data, but this analysis does not prove that they caused the errors.
        """
    )

with tab_predict:
    st.header("Try the sweetness predictor")
    st.write(
        "Choose a fruit type and variety. Then load readings from an existing sample or enter the 18 light readings yourself. The app will estimate the fruit’s sweetness."
    )

    fruit_type_options = sorted(data["fruit_type"].dropna().unique().tolist())
    selected_fruit_type = st.selectbox(
        "Fruit type",
        fruit_type_options,
        key="prediction_fruit_type"
    )

    variety_options = sorted(
        data.loc[
            data["fruit_type"] == selected_fruit_type,
            "harmonised_variety"
        ].dropna().unique().tolist()
    )

    selected_variety = st.selectbox(
        "Variety",
        variety_options,
        key="prediction_variety"
    )

    matching_samples = data[
        (data["fruit_type"] == selected_fruit_type)
        & (data["harmonised_variety"] == selected_variety)
    ].copy()

    sample_labels = matching_samples.apply(
        lambda row: (
            f"{row['source_filename']} | "
            f"{row['brix_value']:.2f} °Brix"
        ),
        axis=1
    ).tolist()

    selected_sample_label = st.selectbox(
        "Use readings from an existing sample (optional)",
        ["Enter readings myself"] + sample_labels
    )

    selected_sample = None
    if selected_sample_label != "Enter readings myself":
        selected_sample = matching_samples.iloc[sample_labels.index(selected_sample_label)]

    st.caption(
        "Enter the average raw light readings. Do not enter optical-density values. The wavelength for each reading is shown beside its channel letter."
    )

    readings = {}
    with st.form("prediction_form"):
        st.subheader("Enter the light readings")
        columns = st.columns(3)

        for index, (channel, wavelength) in enumerate(CHANNELS):
            default_value = (
                float(selected_sample[f"mean_{channel}"])
                if selected_sample is not None
                else float(matching_samples[f"mean_{channel}"].median())
            )

            with columns[index % 3]:
                readings[channel] = st.number_input(
                    f"{channel} — {wavelength} nm",
                    min_value=0.0,
                    value=default_value,
                    step=1.0,
                    format="%.4f",
                    key=f"input_{channel}"
                )

        submitted = st.form_submit_button(
            "Estimate sweetness",
            type="primary",
            use_container_width=True
        )

    if submitted:
        prediction, baseline, residual = predict_brix(
            artifact,
            selected_fruit_type,
            selected_variety,
            readings
        )

        st.divider()
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Estimated sweetness", f"{prediction:.2f} °Brix")
        with c2:
            metric_card("Average for this variety", f"{baseline:.2f} °Brix")
        with c3:
            metric_card("Model adjustment", f"{residual:+.2f} °Brix")

        fruit_count = matching_samples["fruit_group_id"].nunique()
        if fruit_count < 10:
            st.warning(
                f"This variety has only {fruit_count} physical fruit(s) "
                "in the dataset. Treat its prediction with particular caution."
            )
        elif fruit_count < 30:
            st.warning(
                f"This variety has {fruit_count} physical fruits. "
                "The estimate may be less reliable than it is for varieties with more examples."
            )

        st.info(
            "This is an estimate from the model, not a lab test. The app cannot show how uncertain this individual estimate may be."
        )

st.divider()
st.caption(
    "Industrial Placement Project | Main model: Variety-aware Extra Trees | Tested using five fruit-grouped rounds"
)
