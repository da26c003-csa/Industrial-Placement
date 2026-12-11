from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODELING_DIR = ROOT / "outputs" / "modeling"
FIGURE_DIR = ROOT / "outputs" / "figures"

PREDICTION_FILE = MODELING_DIR / "variety_aware_extra_trees_predictions.csv"
RANGE_FILE = MODELING_DIR / "validation_brix_range_metrics.csv"
IMPORTANCE_FILE = MODELING_DIR / "variety_aware_extra_trees_feature_importance.csv"
HIGH_ERROR_FILE = MODELING_DIR / "high_error_fruit_summary.csv"

WAVELENGTHS = {
    "A": 410, "B": 435, "C": 460, "D": 485,
    "E": 510, "F": 535, "G": 560, "H": 585,
    "R": 610, "I": 645, "S": 680, "J": 705,
    "T": 730, "U": 760, "V": 810, "W": 860,
    "K": 900, "L": 940
}


# Aggregate subsample predictions into one record per physical fruit and fold.
def aggregate_predictions(df):
    primary = df[
        (df["dataset"] == "raw_intensity")
        & (df["model"] == "variety_aware_extra_trees")
    ].copy()

    fruit_level = primary.groupby(
        ["fold", "fruit_group_id", "fruit_type", "harmonised_variety"],
        as_index=False
    ).agg(
        actual_brix=("brix_actual", "mean"),
        predicted_brix=("brix_predicted", "mean"),
        subsample_count=("source_filename", "nunique")
    )

    fruit_level["error"] = (
        fruit_level["predicted_brix"] - fruit_level["actual_brix"]
    )
    fruit_level["absolute_error"] = fruit_level["error"].abs()

    return fruit_level


# Create the actual-versus-predicted Brix diagnostic plot.
def plot_actual_vs_predicted(df):
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        df["actual_brix"],
        df["predicted_brix"],
        alpha=0.7,
        edgecolors="black",
        linewidths=0.35
    )

    minimum = min(df["actual_brix"].min(), df["predicted_brix"].min())
    maximum = max(df["actual_brix"].max(), df["predicted_brix"].max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        linewidth=1.5,
        label="Perfect prediction"
    )

    ax.set_xlabel("Actual Brix (°Brix)")
    ax.set_ylabel("Predicted Brix (°Brix)")
    ax.set_title("Actual vs Predicted Brix - Variety-Aware Extra Trees")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "actual_vs_predicted_brix.png", dpi=300)
    plt.close(fig)


# Create the prediction residual distribution plot.
def plot_error_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        df["error"],
        bins=20,
        edgecolor="black",
        alpha=0.8
    )

    ax.axvline(0, linestyle="--", linewidth=1.5, label="Zero error")
    ax.axvline(
        df["error"].mean(),
        linestyle=":",
        linewidth=1.5,
        label=f"Mean error: {df['error'].mean():.2f}"
    )

    ax.set_xlabel("Prediction Error (Predicted - Actual °Brix)")
    ax.set_ylabel("Number of Physical Fruits")
    ax.set_title("Distribution of Prediction Errors")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "prediction_error_distribution.png", dpi=300)
    plt.close(fig)


# Create the model performance comparison across Brix ranges.
def plot_brix_range_performance():
    df = pd.read_csv(RANGE_FILE)
    df = df[df["dataset"] == "raw_intensity"].copy()

    x = range(len(df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.bar(
        [value - width / 2 for value in x],
        df["baseline_rmse"],
        width,
        label="Variety-mean baseline"
    )

    ax.bar(
        [value + width / 2 for value in x],
        df["aware_rmse"],
        width,
        label="Variety-aware Extra Trees"
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["brix_range"], rotation=15, ha="right")
    ax.set_xlabel("Actual Brix Range (°Brix)")
    ax.set_ylabel("RMSE (°Brix)")
    ax.set_title("Prediction RMSE Across Brix Ranges")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rmse_by_brix_range.png", dpi=300)
    plt.close(fig)


# Create the average spectral feature-importance plot across validation folds.
def plot_spectral_feature_importance():
    df = pd.read_csv(IMPORTANCE_FILE)

    df = df[
        (df["dataset"] == "raw_intensity")
        & (df["feature"].str.startswith("spectra__mean_"))
    ].copy()

    df["channel"] = df["feature"].str.replace(
        "spectra__mean_", "", regex=False
    )

    importance = df.groupby("channel").agg(
        mean_importance=("importance", "mean"),
        standard_deviation=("importance", "std"),
        fold_count=("fold", "nunique")
    ).reset_index()

    importance["wavelength_nm"] = importance["channel"].map(WAVELENGTHS)
    importance = importance.sort_values("wavelength_nm")

    importance.to_csv(
        MODELING_DIR / "final_spectral_feature_importance.csv",
        index=False
    )

    importance = importance.sort_values("mean_importance")

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.barh(
        importance["wavelength_nm"].astype(str) + " nm",
        importance["mean_importance"],
        xerr=importance["standard_deviation"],
        capsize=3
    )

    ax.set_xlabel("Mean Feature Importance Across Five Folds")
    ax.set_ylabel("Wavelength")
    ax.set_title("Spectral Feature Importance - Raw Intensity")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "spectral_feature_importance.png", dpi=300)
    plt.close(fig)


# Export a concise summary of the physical fruits with the largest prediction errors.
def export_high_error_summary():
    df = pd.read_csv(HIGH_ERROR_FILE)
    df = df[df["dataset"] == "raw_intensity"].copy()

    columns = [
        "fruit_group_id",
        "fruit_type",
        "harmonised_variety",
        "brix_actual",
        "aware_prediction",
        "absolute_aware_error",
        "reference_gap_median_hours",
        "median_within_reading_channel_cv_percent",
        "maximum_between_subsample_channel_spread_percent",
        "most_unusual_spectral_channel",
        "most_unusual_spectral_wavelength_nm",
        "most_unusual_spectral_z_score",
        "sample_notes"
    ]

    available_columns = [column for column in columns if column in df.columns]

    summary = (
        df.sort_values("absolute_aware_error", ascending=False)
        [available_columns]
        .head(10)
    )

    summary.to_csv(
        MODELING_DIR / "final_high_error_fruit_summary.csv",
        index=False
    )


# Generate all final diagnostic outputs from the existing validation results.
def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(PREDICTION_FILE)
    fruit_level = aggregate_predictions(predictions)

    fruit_level.to_csv(
        MODELING_DIR / "final_physical_fruit_predictions.csv",
        index=False
    )

    plot_actual_vs_predicted(fruit_level)
    plot_error_distribution(fruit_level)
    plot_brix_range_performance()
    plot_spectral_feature_importance()
    export_high_error_summary()

    print("\nFinal diagnostic outputs created successfully.")
    print("Physical fruits:", len(fruit_level))
    print("Validation folds:", fruit_level["fold"].nunique())
    print("\nFigures:")
    for path in sorted(FIGURE_DIR.glob("*.png")):
        print(path)

    print("\nSupporting CSV files:")
    print(MODELING_DIR / "final_physical_fruit_predictions.csv")
    print(MODELING_DIR / "final_spectral_feature_importance.csv")
    print(MODELING_DIR / "final_high_error_fruit_summary.csv")


if __name__ == "__main__":
    main()
