
from pathlib import Path
import re
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = PROCESSED_DIR
INPUT_FILE = PROCESSED_DIR / "subsample_spectral_features.csv"
WAVELENGTHS = [
    410, 435, 460, 485, 510, 535, 560, 585, 610,
    645, 680, 705, 730, 760, 810, 860, 900, 940
]
IDENTIFIER_COLUMNS = [
    "source_filename",
    "fruit_group_id",
    "fruit_type",
    "harmonised_variety",
    "subsample_number",
    "brix_value",
]
METADATA_COLUMNS = [
    "device_id",
    "channel_id",
    "white_reference_filename",
    "white_reference_gap_hours",
    "white_reference_status",
    "reading_count",
]


# Loads the processed spectral feature dataset and validates its required columns.
def load_dataset():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input dataset not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "fruit_group_id",
        "brix_value",
        "white_reference_gap_hours",
        "white_reference_filename",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    return df


# Identifies raw intensity and optical-density feature columns using wavelength values.

def identify_feature_columns(df):
    channel_order = [
        "A", "B", "C", "D", "E", "F",
        "G", "H", "R", "I", "S", "J",
        "T", "U", "V", "W", "K", "L"
    ]

    raw_features = [f"mean_{channel}" for channel in channel_order]
    od_features = [f"od_{channel}" for channel in channel_order]

    missing_raw = [column for column in raw_features if column not in df.columns]
    missing_od = [column for column in od_features if column not in df.columns]

    if missing_raw or missing_od:
        raise ValueError(
            f"Missing feature columns. "
            f"Raw: {missing_raw}; OD: {missing_od}"
        )

    return raw_features, od_features


# Creates a modelling dataset containing predictors, target, identifiers and metadata.

def create_modeling_dataset(df, feature_columns):
    metadata_columns = [
        "fruit_type",
        "fruit_group_id",
        "fruit_number",
        "subsample_number",
        "original_variety",
        "harmonised_variety",
        "brix_value",
        "n_readings",
        "device_id",
        "channel_id",
        "source_filename",
        "received_at_start",
        "received_at_end",
        "white_reference_status",
        "white_reference_filename",
        "white_reference_gap_hours",
    ]

    available_metadata = [
        column for column in metadata_columns
        if column in df.columns
    ]

    required_columns = available_metadata + feature_columns
    modeling_df = df[required_columns].copy()

    modeling_df = modeling_df.dropna(subset=feature_columns)

    if modeling_df.empty:
        raise ValueError("No samples remain after removing missing features.")

    if modeling_df[feature_columns].isna().any().any():
        raise ValueError("Missing values remain in model features.")

    return modeling_df

# Checks sample alignment and confirms that physical fruits are not duplicated unexpectedly.
def validate_modeling_dataset(df, name, feature_columns):
    duplicate_samples = df.duplicated(
        subset=["fruit_group_id", "subsample_number"]
    ).sum() if "subsample_number" in df.columns else 0

    if duplicate_samples:
        raise ValueError(
            f"{name}: found {duplicate_samples} duplicate fruit subsamples."
        )

    if len(feature_columns) != 18:
        raise ValueError(
            f"{name}: expected 18 features, found {len(feature_columns)}."
        )

    print(f"\n{name}")
    print(f"  Samples: {len(df)}")
    print(f"  Physical fruits: {df['fruit_group_id'].nunique()}")
    print(f"  Features: {len(feature_columns)}")
    print(f"  Target range: {df['brix_value'].min():.2f} to {df['brix_value'].max():.2f} °Brix")


# Saves the modelling datasets and verifies that their sample identifiers align.
def save_modeling_datasets(raw_df, od_df, recent_od_df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = OUTPUT_DIR / "modeling_raw_intensity.csv"
    od_path = OUTPUT_DIR / "modeling_white_referenced.csv"
    recent_path = OUTPUT_DIR / "modeling_recent_reference.csv"

    raw_ids = set(raw_df["source_filename"])
    od_ids = set(od_df["source_filename"])
    recent_ids = set(recent_od_df["source_filename"])

    if not od_ids.issubset(raw_ids):
        raise ValueError("OD dataset contains samples missing from raw dataset.")

    if not recent_ids.issubset(od_ids):
        raise ValueError("Recent-reference dataset contains samples missing from OD dataset.")

    unmatched_ids = raw_ids - od_ids

    if len(unmatched_ids) != 2:
        raise ValueError(
            f"Expected 2 unmatched samples, found {len(unmatched_ids)}."
        )

    raw_df.to_csv(raw_path, index=False)
    od_df.to_csv(od_path, index=False)
    recent_od_df.to_csv(recent_path, index=False)

    print("\nDataset validation passed.")
    print(f"  Raw samples: {len(raw_ids)}")
    print(f"  White-referenced samples: {len(od_ids)}")
    print(f"  Recent-reference samples: {len(recent_ids)}")
    print(f"  Samples without white references: {len(unmatched_ids)}")

    print("\nSaved modelling datasets:")
    print(f"  {raw_path}")
    print(f"  {od_path}")
    print(f"  {recent_path}")


# Runs the modelling dataset preparation workflow.
def main():
    df = load_dataset()

    raw_features, od_features = identify_feature_columns(df)

    raw_df = create_modeling_dataset(df, raw_features)
    od_df = create_modeling_dataset(df, od_features)

    recent_df = df[
        df["white_reference_gap_hours"].notna()
        & (df["white_reference_gap_hours"] <= 24)
        & (df["white_reference_gap_hours"] >= 0)
    ].copy()

    recent_od_df = create_modeling_dataset(
        recent_df,
        od_features
    )

    validate_modeling_dataset(
        raw_df,
        "RAW INTENSITY DATASET",
        raw_features
    )

    validate_modeling_dataset(
        od_df,
        "WHITE-REFERENCED DATASET",
        od_features
    )

    validate_modeling_dataset(
        recent_od_df,
        "RECENT-REFERENCE DATASET",
        od_features
    )

    save_modeling_datasets(
        raw_df,
        od_df,
        recent_od_df
    )

    print("\nModelling dataset preparation completed.")


if __name__ == "__main__":
    main()