
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "modeling" / "variety_aware_extra_trees_predictions.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "modeling"

BRIX_BINS = [0, 10, 15, 20, 25, np.inf]
BRIX_LABELS = ["Below 10", "10 to below 15", "15 to below 20", "20 to below 25", "25 and above"]


# Load and validate the out-of-fold prediction data.
def load_predictions():
    predictions = pd.read_csv(PREDICTIONS_PATH)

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
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    return predictions


# Aggregate subsample predictions into one observation per physical fruit.
def aggregate_physical_fruits(predictions):
    group_columns = [
        "dataset",
        "fold",
        "model",
        "fruit_group_id",
        "fruit_type",
        "harmonised_variety",
    ]

    fruit_predictions = (
        predictions
        .groupby(group_columns, as_index=False)
        .agg(
            brix_actual=("brix_actual", "mean"),
            brix_predicted=("brix_predicted", "mean"),
            subsample_count=("source_filename", "nunique"),
        )
    )

    fruit_predictions["prediction_error"] = (
        fruit_predictions["brix_predicted"] - fruit_predictions["brix_actual"]
    )

    fruit_predictions["absolute_error"] = (
        fruit_predictions["prediction_error"].abs()
    )

    return fruit_predictions


# Pair the variety baseline and variety-aware predictions for each fruit.
def create_paired_comparison(fruit_predictions):
    comparison_keys = [
        "dataset",
        "fold",
        "fruit_group_id",
        "fruit_type",
        "harmonised_variety",
    ]

    actual = (
        fruit_predictions
        .groupby(comparison_keys, as_index=False)
        .agg(
            brix_actual=("brix_actual", "mean"),
            subsample_count=("subsample_count", "max"),
        )
    )

    baseline = (
        fruit_predictions[
            fruit_predictions["model"] == "variety_mean"
        ][comparison_keys + ["brix_predicted"]]
        .rename(columns={"brix_predicted": "baseline_prediction"})
    )

    aware = (
        fruit_predictions[
            fruit_predictions["model"] == "variety_aware_extra_trees"
        ][comparison_keys + ["brix_predicted"]]
        .rename(columns={"brix_predicted": "aware_prediction"})
    )

    comparison = (
        actual
        .merge(baseline, on=comparison_keys, validate="one_to_one")
        .merge(aware, on=comparison_keys, validate="one_to_one")
    )

    comparison["brix_range"] = pd.cut(
        comparison["brix_actual"],
        bins=BRIX_BINS,
        labels=BRIX_LABELS,
        right=False,
    )

    comparison["baseline_error"] = (
        comparison["baseline_prediction"] - comparison["brix_actual"]
    )

    comparison["aware_error"] = (
        comparison["aware_prediction"] - comparison["brix_actual"]
    )

    comparison["baseline_absolute_error"] = comparison["baseline_error"].abs()
    comparison["aware_absolute_error"] = comparison["aware_error"].abs()

    comparison["improvement"] = (
        comparison["baseline_absolute_error"]
        - comparison["aware_absolute_error"]
    )

    comparison["result"] = np.select(
        [
            comparison["improvement"] > 1e-9,
            comparison["improvement"] < -1e-9,
        ],
        ["Improved", "Worsened"],
        default="Unchanged",
    )

    return comparison


# Calculate prediction metrics for each actual Brix range and dataset.
def calculate_brix_range_metrics(comparison):
    records = []

    for (dataset, brix_range), group in comparison.groupby(
        ["dataset", "brix_range"],
        observed=True,
    ):
        if group.empty:
            continue

        baseline_rmse = np.sqrt(np.mean(group["baseline_error"] ** 2))
        aware_rmse = np.sqrt(np.mean(group["aware_error"] ** 2))

        baseline_mae = group["baseline_absolute_error"].mean()
        aware_mae = group["aware_absolute_error"].mean()

        records.append(
            {
                "dataset": dataset,
                "brix_range": str(brix_range),
                "physical_fruits": len(group),
                "actual_brix_min": group["brix_actual"].min(),
                "actual_brix_max": group["brix_actual"].max(),
                "baseline_rmse": baseline_rmse,
                "aware_rmse": aware_rmse,
                "rmse_difference": aware_rmse - baseline_rmse,
                "rmse_reduction_percent": (
                    (baseline_rmse - aware_rmse) / baseline_rmse * 100
                    if baseline_rmse > 0 else np.nan
                ),
                "baseline_mae": baseline_mae,
                "aware_mae": aware_mae,
                "baseline_mean_error": group["baseline_error"].mean(),
                "aware_mean_error": group["aware_error"].mean(),
                "improved_fruits": (group["result"] == "Improved").sum(),
                "worsened_fruits": (group["result"] == "Worsened").sum(),
                "unchanged_fruits": (group["result"] == "Unchanged").sum(),
            }
        )

    return pd.DataFrame(records)


# Save the diagnostic tables and print the main results.
def save_results(comparison, metrics):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison_path = OUTPUT_DIR / "validation_brix_range_fruit_details.csv"
    metrics_path = OUTPUT_DIR / "validation_brix_range_metrics.csv"

    comparison.to_csv(comparison_path, index=False)
    metrics.to_csv(metrics_path, index=False)

    print("\nPHYSICAL-FRUIT COUNTS BY BRIX RANGE")
    print("----------------------------------")
    print(
        comparison.groupby(
            ["dataset", "brix_range"],
            observed=True,
        ).size().to_string()
    )

    print("\nERROR METRICS BY BRIX RANGE")
    print("---------------------------")
    print(metrics.round(3).to_string(index=False))

    print("\nSaved:")
    print(comparison_path)
    print(metrics_path)


# Run the Brix-range error analysis.
def main():
    predictions = load_predictions()
    fruit_predictions = aggregate_physical_fruits(predictions)
    comparison = create_paired_comparison(fruit_predictions)
    metrics = calculate_brix_range_metrics(comparison)
    save_results(comparison, metrics)


if __name__ == "__main__":
    main()
