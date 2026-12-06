from pathlib import Path

import numpy as np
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
    "A": 410,
    "B": 435,
    "C": 460,
    "D": 485,
    "E": 510,
    "F": 535,
    "G": 560,
    "H": 585,
    "R": 610,
    "I": 645,
    "S": 680,
    "J": 705,
    "T": 730,
    "U": 760,
    "V": 810,
    "W": 860,
    "K": 900,
    "L": 940,
}

OD_COLUMNS = [f"od_{channel}" for channel in CHANNEL_WAVELENGTHS]

print("\nLoading spectral dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Total subsamples: {len(df)}")

# Convert optical-density columns to numeric values.
df[OD_COLUMNS] = df[OD_COLUMNS].apply(
    pd.to_numeric,
    errors="coerce"
)

metadata_columns = [
    "fruit_type",
    "fruit_group_id",
    "fruit_number",
    "subsample_number",
    "original_variety",
    "harmonised_variety",
    "brix_value",
    "device_id",
    "channel_id",
    "source_filename",
    "white_reference_status",
    "white_reference_filename",
    "white_reference_gap_hours",
    "white_reference_within_24h",
]

spectral_data = df[
    metadata_columns + OD_COLUMNS
].melt(
    id_vars=metadata_columns,
    value_vars=OD_COLUMNS,
    var_name="spectral_channel",
    value_name="optical_density"
)

# Remove unavailable optical-density measurements.
spectral_data = spectral_data.dropna(
    subset=["optical_density"]
).copy()

# Extract the channel identifier.
spectral_data["channel"] = (
    spectral_data["spectral_channel"].str.replace(
        "od_", "", regex=False
    )
)

# Add wavelength information.
spectral_data["wavelength_nm"] = (
    spectral_data["channel"].map(CHANNEL_WAVELENGTHS)
)

print(f"Valid optical-density readings: {len(spectral_data)}")

channel_summary = (
    spectral_data
    .groupby(
        ["channel", "wavelength_nm"]
    )["optical_density"]
    .agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        minimum="min",
        maximum="max",
        percentile_01=lambda x: x.quantile(0.01),
        percentile_99=lambda x: x.quantile(0.99),
    )
    .reset_index()
    .sort_values("wavelength_nm")
)

channel_summary.to_csv(
    OUTPUT_DIR / "od_channel_summary.csv",
    index=False
)

# Calculate the 1st and 99th percentiles separately for each spectral channel.

spectral_data["lower_limit"] = (
    spectral_data.groupby("channel")["optical_density"]
    .transform(lambda x: x.quantile(0.01))
)

spectral_data["upper_limit"] = (
    spectral_data.groupby("channel")["optical_density"]
    .transform(lambda x: x.quantile(0.99))
)

# Screening flags (Not automatic exclusions)
spectral_data["extreme_flag"] = np.select(
    [
        spectral_data["optical_density"]
        < spectral_data["lower_limit"],

        spectral_data["optical_density"]
        > spectral_data["upper_limit"],
    ],
    [
        "Below 1st percentile",
        "Above 99th percentile",
    ],
    default="Within percentile limits"
)

extreme_observations = spectral_data[
    spectral_data["extreme_flag"]
    != "Within percentile limits"
].copy()

extreme_observations = extreme_observations.sort_values(
    "optical_density"
)

extreme_observations.to_csv(
    OUTPUT_DIR / "od_extreme_observations.csv",
    index=False
)

sample_summary = (
    spectral_data
    .groupby(
        [
            "fruit_group_id",
            "subsample_number",
            "fruit_type",
            "harmonised_variety",
            "brix_value",
            "source_filename",
            "white_reference_filename",
            "white_reference_gap_hours",
            "device_id",
        ],
        dropna=False
    )
    .agg(
        minimum_od=("optical_density", "min"),
        maximum_od=("optical_density", "max"),
        mean_od=("optical_density", "mean"),
        od_range=(
            "optical_density",
            lambda x: x.max() - x.min()
        ),
        extreme_channel_count=(
            "extreme_flag",
            lambda x: (x != "Within percentile limits").sum()
        ),
    )
    .reset_index()
)

# Identify the wavelengths associated with each sample
minimum_channels = (
    spectral_data.loc[
        spectral_data.groupby(
            ["fruit_group_id", "subsample_number"]
        )["optical_density"].idxmin(),
        ["fruit_group_id", "subsample_number", "wavelength_nm"]
    ]
    .rename(columns={"wavelength_nm": "minimum_od_wavelength"})
)

maximum_channels = (
    spectral_data.loc[
        spectral_data.groupby(
            ["fruit_group_id", "subsample_number"]
        )["optical_density"].idxmax(),
        ["fruit_group_id", "subsample_number", "wavelength_nm"]
    ]
    .rename(columns={"wavelength_nm": "maximum_od_wavelength"})
)

sample_summary = sample_summary.merge(
    minimum_channels,
    on=["fruit_group_id", "subsample_number"],
    how="left"
)

sample_summary = sample_summary.merge(
    maximum_channels,
    on=["fruit_group_id", "subsample_number"],
    how="left"
)

sample_summary = sample_summary.sort_values(
    "maximum_od",
    ascending=False
)

sample_summary.to_csv(
    OUTPUT_DIR / "od_sample_summary.csv",
    index=False
)

print("\n" + "=" * 55)
print("SPECTRAL OUTLIER INVESTIGATION")
print("=" * 55)

print("\nOverall optical-density statistics:")

print(
    spectral_data["optical_density"].describe()
)

print("\nChannel-wise optical-density summary:")

print(
    channel_summary[
        [
            "wavelength_nm",
            "count",
            "mean",
            "minimum",
            "maximum",
            "percentile_01",
            "percentile_99",
        ]
    ].round(4).to_string(index=False)
)

print("\nNumber of percentile-based extreme observations:")

print(
    extreme_observations["extreme_flag"]
    .value_counts()
    .to_string()
)

print("\nTop 10 subsamples by maximum optical density:")

print(
    sample_summary[
        [
            "fruit_group_id",
            "subsample_number",
            "harmonised_variety",
            "brix_value",
            "maximum_od",
            "maximum_od_wavelength",
            "white_reference_gap_hours",
            "extreme_channel_count",
        ]
    ].head(10).round(4).to_string(index=False)
)

print("\nBottom 10 subsamples by minimum optical density:")

print(
    sample_summary.sort_values("minimum_od")[
        [
            "fruit_group_id",
            "subsample_number",
            "harmonised_variety",
            "brix_value",
            "minimum_od",
            "minimum_od_wavelength",
            "white_reference_gap_hours",
            "extreme_channel_count",
        ]
    ].head(10).round(4).to_string(index=False)
)

print("\nInvestigation files saved to:")
print(OUTPUT_DIR)

print("\nInvestigation completed.")