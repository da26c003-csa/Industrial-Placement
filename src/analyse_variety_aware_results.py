
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTION_FILE = PROJECT_ROOT / "outputs" / "modeling" / "variety_aware_extra_trees_predictions.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "modeling"
PLOT_DIR = PROJECT_ROOT / "outputs" / "plots"

DATASETS = ["raw_intensity", "white_referenced", "recent_reference"]
BASELINE_MODEL = "variety_mean"
AWARE_MODEL = "variety_aware_extra_trees"
BOOTSTRAP_REPLICATES = 2000
RANDOM_SEED = 42


# Load and validate the out-of-fold prediction file.
def load_predictions():
    predictions = pd.read_csv(PREDICTION_FILE)

    required_columns = [
        "dataset",
        "fold",
        "model",
        "source_filename",
        "fruit_group_id",
        "fruit_type",
        "harmonised_variety",
        "brix_actual",
        "brix_predicted",
    ]

    missing_columns = set(required_columns) - set(predictions.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    if predictions[required_columns].isnull().any().any():
        raise ValueError("The prediction file contains missing required values.")

    return predictions


# Aggregate subsample predictions into one row per physical fruit and model.
def aggregate_physical_fruits(predictions):
    grouping_columns = [
        "dataset",
        "fold",
        "model",
        "fruit_group_id",
        "fruit_type",
        "harmonised_variety",
    ]

    fruit_predictions = (
        predictions.groupby(grouping_columns, as_index=False)
        .agg(
            brix_actual=("brix_actual", "mean"),
            brix_predicted=("brix_predicted", "mean"),
            subsample_count=("source_filename", "nunique"),
        )
    )

    fruit_predictions["signed_error"] = (
        fruit_predictions["brix_predicted"] - fruit_predictions["brix_actual"]
    )

    fruit_predictions["absolute_error"] = (
        fruit_predictions["signed_error"].abs()
    )

    return fruit_predictions


# Compare the baseline and variety-aware predictions for identical physical fruits.
def create_fruit_comparison(fruit_predictions):
    index_columns = [
        "dataset",
        "fold",
        "fruit_group_id",
        "fruit_type",
        "harmonised_variety",
    ]

    actual = (
        fruit_predictions.groupby(index_columns, as_index=False)
        .agg(
            brix_actual=("brix_actual", "mean"),
            subsample_count=("subsample_count", "max"),
        )
    )

    baseline = (
        fruit_predictions[
            fruit_predictions["model"] == BASELINE_MODEL
        ][index_columns + ["brix_predicted", "absolute_error", "signed_error"]]
        .rename(
            columns={
                "brix_predicted": "baseline_prediction",
                "absolute_error": "baseline_absolute_error",
                "signed_error": "baseline_signed_error",
            }
        )
    )

    aware = (
        fruit_predictions[
            fruit_predictions["model"] == AWARE_MODEL
        ][index_columns + ["brix_predicted", "absolute_error", "signed_error"]]
        .rename(
            columns={
                "brix_predicted": "aware_prediction",
                "absolute_error": "aware_absolute_error",
                "signed_error": "aware_signed_error",
            }
        )
    )

    comparison = actual.merge(baseline, on=index_columns, validate="one_to_one")
    comparison = comparison.merge(aware, on=index_columns, validate="one_to_one")

    comparison["absolute_error_improvement"] = (
        comparison["baseline_absolute_error"]
        - comparison["aware_absolute_error"]
    )

    comparison["improvement_status"] = np.select(
        [
            comparison["absolute_error_improvement"] > 0,
            comparison["absolute_error_improvement"] < 0,
        ],
        ["Improved", "Worsened"],
        default="Unchanged",
    )

    if comparison.duplicated(["dataset", "fruit_group_id"]).any():
        raise ValueError("Duplicate physical fruits found in the comparison.")

    return comparison


# Calculate RMSE, MAE and R-squared for a set of predictions.
def calculate_metrics(actual, predicted):
    return {
        "samples": len(actual),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted) if len(actual) > 1 else np.nan,
    }


# Calculate performance separately for each outer validation fold.
def calculate_fold_metrics(comparison):
    records = []

    for dataset in DATASETS:
        dataset_data = comparison[comparison["dataset"] == dataset]

        for fold in sorted(dataset_data["fold"].unique()):
            fold_data = dataset_data[dataset_data["fold"] == fold]

            for model, prediction_column in [
                (BASELINE_MODEL, "baseline_prediction"),
                (AWARE_MODEL, "aware_prediction"),
            ]:
                metrics = calculate_metrics(
                    fold_data["brix_actual"],
                    fold_data[prediction_column],
                )

                records.append({
                    "dataset": dataset,
                    "fold": fold,
                    "model": model,
                    **metrics,
                })

    return pd.DataFrame(records)


# Estimate paired RMSE improvement using bootstrap resampling of physical fruits.
def calculate_bootstrap_summary(comparison):
    rng = np.random.default_rng(RANDOM_SEED)
    records = []

    for dataset in DATASETS:
        dataset_data = comparison[
            comparison["dataset"] == dataset
        ].reset_index(drop=True)

        actual = dataset_data["brix_actual"].to_numpy()
        baseline = dataset_data["baseline_prediction"].to_numpy()
        aware = dataset_data["aware_prediction"].to_numpy()

        baseline_rmse = np.sqrt(np.mean((actual - baseline) ** 2))
        aware_rmse = np.sqrt(np.mean((actual - aware) ** 2))

        differences = np.empty(BOOTSTRAP_REPLICATES)

        for replicate in range(BOOTSTRAP_REPLICATES):
            indices = rng.integers(0, len(dataset_data), len(dataset_data))

            sampled_actual = actual[indices]
            sampled_baseline = baseline[indices]
            sampled_aware = aware[indices]

            baseline_sample_rmse = np.sqrt(
                np.mean((sampled_actual - sampled_baseline) ** 2)
            )

            aware_sample_rmse = np.sqrt(
                np.mean((sampled_actual - sampled_aware) ** 2)
            )

            differences[replicate] = (
                aware_sample_rmse - baseline_sample_rmse
            )

        lower, upper = np.percentile(differences, [2.5, 97.5])

        records.append({
            "dataset": dataset,
            "physical_fruits": len(dataset_data),
            "baseline_rmse": baseline_rmse,
            "aware_rmse": aware_rmse,
            "rmse_difference_aware_minus_baseline": aware_rmse - baseline_rmse,
            "rmse_difference_ci_lower": lower,
            "rmse_difference_ci_upper": upper,
            "rmse_reduction_percent": (
                (baseline_rmse - aware_rmse) / baseline_rmse
            ) * 100,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        })

    return pd.DataFrame(records)


# Compare both models within each fruit variety.
def calculate_variety_metrics(comparison):
    records = []

    for (dataset, variety), group in comparison.groupby(
        ["dataset", "harmonised_variety"]
    ):
        for model, prediction_column in [
            (BASELINE_MODEL, "baseline_prediction"),
            (AWARE_MODEL, "aware_prediction"),
        ]:
            metrics = calculate_metrics(
                group["brix_actual"],
                group[prediction_column],
            )

            records.append({
                "dataset": dataset,
                "variety": variety,
                "model": model,
                **metrics,
            })

    return pd.DataFrame(records)


# Summarise how often the spectral correction improves or worsens fruit predictions.
def calculate_improvement_summary(comparison):
    summary = (
        comparison.groupby(["dataset", "improvement_status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for status in ["Improved", "Worsened", "Unchanged"]:
        if status not in summary.columns:
            summary[status] = 0

    summary["total_fruits"] = (
        summary["Improved"] + summary["Worsened"] + summary["Unchanged"]
    )

    summary["improved_percent"] = (
        summary["Improved"] / summary["total_fruits"]
    ) * 100

    return summary


# Generate actual-versus-predicted and residual diagnostic plots.
def create_diagnostic_plots(comparison):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    for dataset in DATASETS:
        data = comparison[comparison["dataset"] == dataset]

        if data.empty:
            continue

        figure, axis = plt.subplots(figsize=(8, 7))

        axis.scatter(
            data["brix_actual"],
            data["baseline_prediction"],
            alpha=0.55,
            label="Variety mean",
        )

        axis.scatter(
            data["brix_actual"],
            data["aware_prediction"],
            alpha=0.55,
            label="Variety-aware Extra Trees",
        )

        lower = min(
            data["brix_actual"].min(),
            data["baseline_prediction"].min(),
            data["aware_prediction"].min(),
        )

        upper = max(
            data["brix_actual"].max(),
            data["baseline_prediction"].max(),
            data["aware_prediction"].max(),
        )

        axis.plot([lower, upper], [lower, upper], linestyle="--")

        axis.set_xlabel("Actual Brix")
        axis.set_ylabel("Predicted Brix")
        axis.set_title(f"Actual vs Predicted Brix - {dataset}")
        axis.legend()
        axis.grid(alpha=0.25)

        figure.tight_layout()
        figure.savefig(
            PLOT_DIR / f"validation_actual_vs_predicted_{dataset}.png",
            dpi=300,
        )
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(10, 6))

        varieties = sorted(data["harmonised_variety"].unique())

        baseline_residuals = [
            data.loc[
                data["harmonised_variety"] == variety,
                "baseline_signed_error",
            ].to_numpy()
            for variety in varieties
        ]

        aware_residuals = [
            data.loc[
                data["harmonised_variety"] == variety,
                "aware_signed_error",
            ].to_numpy()
            for variety in varieties
        ]

        positions = np.arange(len(varieties))

        axis.boxplot(
            baseline_residuals,
            positions=positions - 0.18,
            widths=0.3,
            patch_artist=False,
        )

        axis.boxplot(
            aware_residuals,
            positions=positions + 0.18,
            widths=0.3,
            patch_artist=False,
        )

        axis.axhline(0, linestyle="--")
        axis.set_xticks(positions)
        axis.set_xticklabels(varieties, rotation=25, ha="right")
        axis.set_xlabel("Fruit Variety")
        axis.set_ylabel("Prediction Residual (Predicted - Actual Brix)")
        axis.set_title(f"Residuals by Variety - {dataset}")
        axis.legend(
            [
                plt.Line2D([], [], color="black"),
                plt.Line2D([], [], color="black", linestyle="--"),
            ],
            ["Variety mean / Variety-aware", "Zero residual"],
        )
        axis.grid(axis="y", alpha=0.25)

        figure.tight_layout()
        figure.savefig(
            PLOT_DIR / f"validation_residuals_by_variety_{dataset}.png",
            dpi=300,
        )
        plt.close(figure)


# Run the complete validation analysis and save its outputs.
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = load_predictions()
    fruit_predictions = aggregate_physical_fruits(predictions)
    comparison = create_fruit_comparison(fruit_predictions)

    fold_metrics = calculate_fold_metrics(comparison)
    bootstrap_summary = calculate_bootstrap_summary(comparison)
    variety_metrics = calculate_variety_metrics(comparison)
    improvement_summary = calculate_improvement_summary(comparison)

    comparison.to_csv(
        OUTPUT_DIR / "validation_fruit_comparison.csv",
        index=False,
    )

    fold_metrics.to_csv(
        OUTPUT_DIR / "validation_fold_metrics.csv",
        index=False,
    )

    bootstrap_summary.to_csv(
        OUTPUT_DIR / "validation_bootstrap_summary.csv",
        index=False,
    )

    variety_metrics.to_csv(
        OUTPUT_DIR / "validation_variety_metrics.csv",
        index=False,
    )

    improvement_summary.to_csv(
        OUTPUT_DIR / "validation_improvement_summary.csv",
        index=False,
    )

    create_diagnostic_plots(comparison)

    print("\nPHYSICAL-FRUIT VALIDATION")
    print("------------------------")
    print(f"Total comparison rows: {len(comparison)}")
    print(comparison.groupby("dataset")["fruit_group_id"].nunique())

    print("\nFOLD METRICS")
    print("------------")
    print(fold_metrics.to_string(index=False))

    print("\nPAIRED BOOTSTRAP SUMMARY")
    print("-----------------------")
    print(bootstrap_summary.to_string(index=False))

    print("\nIMPROVEMENT SUMMARY")
    print("-------------------")
    print(improvement_summary.to_string(index=False))

    print("\nSaved validation CSVs and diagnostic plots.")


if __name__ == "__main__":
    main()
