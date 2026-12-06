from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "subsample_spectral_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL_WAVELENGTHS = {
    "A": 410, "B": 435, "C": 460, "D": 485,
    "E": 510, "F": 535, "G": 560, "H": 585,
    "R": 610, "I": 645, "S": 680, "J": 705,
    "T": 730, "U": 760, "V": 810, "W": 860,
    "K": 900, "L": 940,
}

OD_COLUMNS = [f"od_{channel}" for channel in CHANNEL_WAVELENGTHS]


# Loads the processed dataset and prepares the optical-density columns.
def load_data():
    df = pd.read_csv(INPUT_FILE)

    df[OD_COLUMNS] = df[OD_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df["white_reference_gap_hours"] = pd.to_numeric(
        df["white_reference_gap_hours"],
        errors="coerce"
    )

    return df


# Assigns each matched sample to a reference-age category.
def assign_reference_age(df):
    conditions = [
        df["white_reference_gap_hours"].isna(),
        df["white_reference_gap_hours"] <= 24,
        df["white_reference_gap_hours"] <= 24 * 7,
        df["white_reference_gap_hours"] <= 24 * 14,
        df["white_reference_gap_hours"] > 24 * 14,
    ]

    categories = [
        "Unmatched",
        "Within 24 hours",
        "1 to 7 days",
        "7 to 14 days",
        "Over 14 days",
    ]

    df["reference_age_category"] = pd.Categorical(
        pd.Series(
            pd.Categorical(
                pd.cut(
                    df["white_reference_gap_hours"],
                    bins=[-float("inf"), 24, 168, 336, float("inf")],
                    labels=categories[1:]
                )
            ),
            index=df.index
        ),
        categories=categories,
        ordered=True
    )

    df.loc[
        df["white_reference_gap_hours"].isna(),
        "reference_age_category"
    ] = "Unmatched"

    return df


# Converts the optical-density columns into one row per sample and wavelength.
def create_long_format(df):
    metadata = [
        "fruit_group_id",
        "subsample_number",
        "fruit_type",
        "harmonised_variety",
        "brix_value",
        "device_id",
        "source_filename",
        "white_reference_filename",
        "white_reference_gap_hours",
        "reference_age_category",
    ]

    long_df = df[metadata + OD_COLUMNS].melt(
        id_vars=metadata,
        value_vars=OD_COLUMNS,
        var_name="spectral_channel",
        value_name="optical_density"
    )

    long_df = long_df.dropna(
        subset=["optical_density"]
    ).copy()

    long_df["channel"] = long_df["spectral_channel"].str.replace(
        "od_", "",
        regex=False
    )

    long_df["wavelength_nm"] = long_df["channel"].map(
        CHANNEL_WAVELENGTHS
    )

    return long_df


# Calculates optical-density statistics for each white-reference file.
def analyse_reference_files(long_df):
    summary = (
        long_df.groupby(
            "white_reference_filename",
            dropna=False
        )
        .agg(
            sample_count=("source_filename", "nunique"),
            channel_count=("wavelength_nm", "nunique"),
            mean_od=("optical_density", "mean"),
            median_od=("optical_density", "median"),
            minimum_od=("optical_density", "min"),
            maximum_od=("optical_density", "max"),
            od_std=("optical_density", "std"),
            median_reference_age_hours=(
                "white_reference_gap_hours", "median"
            ),
            variety_count=("harmonised_variety", "nunique"),
        )
        .reset_index()
        .sort_values("sample_count", ascending=False)
    )

    summary.to_csv(
        OUTPUT_DIR / "reference_file_effects.csv",
        index=False
    )

    return summary


# Compares optical-density distributions across devices.
def analyse_devices(long_df):
    summary = (
        long_df.groupby("device_id", dropna=False)
        .agg(
            measurement_count=("optical_density", "count"),
            sample_count=("source_filename", "nunique"),
            mean_od=("optical_density", "mean"),
            median_od=("optical_density", "median"),
            minimum_od=("optical_density", "min"),
            maximum_od=("optical_density", "max"),
            od_std=("optical_density", "std"),
            median_reference_age_hours=(
                "white_reference_gap_hours", "median"
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_DIR / "device_effects.csv",
        index=False
    )

    return summary


# Compares optical-density distributions across reference-age categories.
def analyse_reference_age(long_df):
    summary = (
        long_df.groupby(
            "reference_age_category",
            observed=False
        )
        .agg(
            measurement_count=("optical_density", "count"),
            sample_count=("source_filename", "nunique"),
            mean_od=("optical_density", "mean"),
            median_od=("optical_density", "median"),
            minimum_od=("optical_density", "min"),
            maximum_od=("optical_density", "max"),
            od_std=("optical_density", "std"),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_DIR / "reference_age_effects.csv",
        index=False
    )

    return summary


# Examines whether variety-level differences vary across reference files.
def analyse_variety_by_reference(long_df):
    summary = (
        long_df.groupby(
            [
                "white_reference_filename",
                "harmonised_variety",
            ],
            dropna=False
        )
        .agg(
            sample_count=("source_filename", "nunique"),
            mean_od=("optical_density", "mean"),
            median_od=("optical_density", "median"),
            minimum_od=("optical_density", "min"),
            maximum_od=("optical_density", "max"),
            od_std=("optical_density", "std"),
        )
        .reset_index()
        .sort_values(
            ["white_reference_filename", "harmonised_variety"]
        )
    )

    summary.to_csv(
        OUTPUT_DIR / "variety_by_reference_effects.csv",
        index=False
    )

    return summary


# Compares optical-density distributions by wavelength and reference file.
def analyse_wavelength_by_reference(long_df):
    summary = (
        long_df.groupby(
            [
                "white_reference_filename",
                "wavelength_nm",
            ],
            dropna=False
        )
        .agg(
            sample_count=("source_filename", "nunique"),
            mean_od=("optical_density", "mean"),
            median_od=("optical_density", "median"),
            minimum_od=("optical_density", "min"),
            maximum_od=("optical_density", "max"),
            od_std=("optical_density", "std"),
        )
        .reset_index()
        .sort_values(
            ["white_reference_filename", "wavelength_nm"]
        )
    )

    summary.to_csv(
        OUTPUT_DIR / "wavelength_by_reference_effects.csv",
        index=False
    )

    return summary


# Runs the reference-quality investigation and saves all summary reports.
def main():
    print("\nLoading spectral dataset...")

    df = load_data()

    df = assign_reference_age(df)

    matched_df = df[
        df["white_reference_status"].notna()
        & df["white_reference_filename"].notna()
    ].copy()

    matched_df = matched_df.dropna(
        subset=OD_COLUMNS,
        how="all"
    )

    print(f"Total subsamples: {len(df)}")
    print(f"Matched subsamples: {len(matched_df)}")

    long_df = create_long_format(matched_df)

    print(f"Valid optical-density readings: {len(long_df)}")

    reference_summary = analyse_reference_files(long_df)
    device_summary = analyse_devices(long_df)
    age_summary = analyse_reference_age(long_df)
    variety_summary = analyse_variety_by_reference(long_df)
    wavelength_summary = analyse_wavelength_by_reference(long_df)

    print("\nREFERENCE FILE SUMMARY")
    print(reference_summary.round(4).to_string(index=False))

    print("\nDEVICE SUMMARY")
    print(device_summary.round(4).to_string(index=False))

    print("\nREFERENCE AGE SUMMARY")
    print(age_summary.round(4).to_string(index=False))

    print("\nVARIETY BY REFERENCE SUMMARY")
    print(variety_summary.round(4).to_string(index=False))

    print("\nWAVELENGTH BY REFERENCE SUMMARY")
    print(wavelength_summary.round(4).to_string(index=False))

    print("\nInvestigation files saved to:")
    print(OUTPUT_DIR)

    print("\nInvestigation completed.")


if __name__ == "__main__":
    main()