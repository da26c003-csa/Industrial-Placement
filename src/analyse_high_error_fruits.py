from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETAILS_PATH = PROJECT_ROOT / "outputs" / "modeling" / "validation_brix_range_fruit_details.csv"
RAW_MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "modeling_raw_intensity.csv"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "subsample_spectral_features.csv"
OD_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "metrics" / "od_sample_summary.csv"
RAW_DATA_DIR = PROJECT_ROOT / "Project_Datasets" / "organized_fruit_csvs"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "modeling"

CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]
WAVELENGTHS = {
    "A": 410, "B": 435, "C": 460, "D": 485, "E": 510, "F": 535,
    "G": 560, "H": 585, "R": 610, "I": 645, "S": 680, "J": 705,
    "T": 730, "U": 760, "V": 810, "W": 860, "K": 900, "L": 940,
}


# Return a median without emitting warnings when all values are missing.
def safe_median(values):
    valid_values = pd.Series(values).dropna()
    return valid_values.median() if not valid_values.empty else np.nan


# Load and validate the prediction, modelling, and reference summary files.
def load_inputs():
    required_paths = [DETAILS_PATH, RAW_MODEL_PATH, FEATURES_PATH, OD_SUMMARY_PATH]

    missing_paths = [str(path) for path in required_paths if not path.exists()]

    if missing_paths:
        raise FileNotFoundError("Missing required input files:\n" + "\n".join(missing_paths))

    details = pd.read_csv(DETAILS_PATH)
    raw_model = pd.read_csv(RAW_MODEL_PATH)
    features = pd.read_csv(FEATURES_PATH)
    od_summary = pd.read_csv(OD_SUMMARY_PATH)

    required_detail_columns = {
        "dataset", "fold", "fruit_group_id", "fruit_type", "harmonised_variety",
        "brix_actual", "baseline_prediction", "aware_prediction", "baseline_error", "aware_error",
    }
    required_model_columns = {
        "fruit_group_id", "fruit_type", "harmonised_variety", "brix_value", "n_readings",
        "device_id", "channel_id", "source_filename", "received_at_start", "received_at_end",
        "white_reference_status", "white_reference_filename", "white_reference_gap_hours",
    }

    missing_detail_columns = required_detail_columns - set(details.columns)
    missing_model_columns = required_model_columns - set(raw_model.columns)

    if missing_detail_columns:
        raise ValueError(f"Missing columns in validation details: {sorted(missing_detail_columns)}")

    if missing_model_columns:
        raise ValueError(f"Missing columns in raw modelling data: {sorted(missing_model_columns)}")

    missing_channels = {f"mean_{channel}" for channel in CHANNELS} - set(raw_model.columns)

    if missing_channels:
        raise ValueError(f"Missing spectral columns in raw modelling data: {sorted(missing_channels)}")

    return details, raw_model, features, od_summary


# Select the twenty physical fruits with the largest absolute raw-intensity prediction errors.
def select_worst_fruits(details):
    raw_results = details.loc[details["dataset"] == "raw_intensity"].copy()
    raw_results["absolute_aware_error"] = raw_results["aware_error"].abs()
    top_fruits = raw_results.nlargest(20, "absolute_aware_error").copy()

    if top_fruits["fruit_group_id"].duplicated().any():
        raise ValueError("The validation details contain duplicate raw-intensity fruit records.")

    return top_fruits


# Calculate within-subsample variability for every spectral channel in each original reading file.
def analyse_original_readings(raw_model, top_fruits):
    selected = raw_model[raw_model["fruit_group_id"].isin(top_fruits["fruit_group_id"])].copy()
    sample_records = []
    channel_records = []

    for _, sample in selected.iterrows():
        source_path = RAW_DATA_DIR / str(sample["fruit_type"]) / str(sample["source_filename"])
        sample_record = {
            "fruit_group_id": sample["fruit_group_id"],
            "source_filename": sample["source_filename"],
            "file_found": source_path.exists(),
        }

        if not source_path.exists():
            sample_record["read_error"] = "Original CSV not found"
            sample_records.append(sample_record)
            continue

        original = pd.read_csv(source_path)
        available_channels = [channel for channel in CHANNELS if channel in original.columns]

        if not available_channels:
            sample_record["read_error"] = "No expected spectral channel columns found"
            sample_records.append(sample_record)
            continue

        readings = original[available_channels].apply(pd.to_numeric, errors="coerce")
        means = readings.mean()
        standard_deviations = readings.std(ddof=1)
        coefficients = standard_deviations.div(means.abs().replace(0, np.nan)).mul(100)
        zero_counts = readings.eq(0).sum()
        negative_counts = readings.lt(0).sum()
        notes = []

        if "sub_sample_notes" in original.columns:
            notes = original["sub_sample_notes"].dropna().astype(str).unique().tolist()

        max_cv_channel = coefficients.idxmax() if coefficients.notna().any() else None
        sample_record.update(
            {
                "original_reading_count": len(original),
                "median_channel_cv_percent": coefficients.median(),
                "max_channel_cv_percent": coefficients.max(),
                "max_cv_channel": max_cv_channel,
                "channels_with_zero_readings": ";".join(zero_counts[zero_counts > 0].index.tolist()),
                "total_zero_readings": int(zero_counts.sum()),
                "total_negative_readings": int(negative_counts.sum()),
                "notes": " | ".join(notes),
            }
        )
        sample_records.append(sample_record)

        for channel in available_channels:
            channel_records.append(
                {
                    "fruit_group_id": sample["fruit_group_id"],
                    "source_filename": sample["source_filename"],
                    "channel": channel,
                    "wavelength_nm": WAVELENGTHS[channel],
                    "reading_count": int(readings[channel].count()),
                    "mean_intensity": means[channel],
                    "standard_deviation": standard_deviations[channel],
                    "coefficient_of_variation_percent": coefficients[channel],
                    "minimum_intensity": readings[channel].min(),
                    "maximum_intensity": readings[channel].max(),
                    "zero_reading_count": int(zero_counts[channel]),
                    "negative_reading_count": int(negative_counts[channel]),
                }
            )

    return pd.DataFrame(sample_records), pd.DataFrame(channel_records)


# Calculate spectral-profile differences between each selected fruit and other fruits of the same variety.
def calculate_variety_spectral_context(raw_model, top_fruits):
    feature_columns = [f"mean_{channel}" for channel in CHANNELS]
    fruit_features = (
        raw_model
        .groupby(["fruit_group_id", "fruit_type", "harmonised_variety"], as_index=False)[feature_columns]
        .mean()
    )
    selected_ids = set(top_fruits["fruit_group_id"])
    selected_features = fruit_features[fruit_features["fruit_group_id"].isin(selected_ids)]
    profile_records = []
    context_records = []

    for _, fruit in selected_features.iterrows():
        cohort = fruit_features[
            (fruit_features["harmonised_variety"] == fruit["harmonised_variety"])
            & (fruit_features["fruit_group_id"] != fruit["fruit_group_id"])
        ]
        z_scores = []

        for channel in CHANNELS:
            column = f"mean_{channel}"
            cohort_mean = cohort[column].mean()
            cohort_std = cohort[column].std(ddof=1)
            z_score = (
                (fruit[column] - cohort_mean) / cohort_std
                if pd.notna(cohort_std) and cohort_std > 0 else np.nan
            )
            z_scores.append((channel, z_score))
            profile_records.append(
                {
                    "fruit_group_id": fruit["fruit_group_id"],
                    "fruit_type": fruit["fruit_type"],
                    "harmonised_variety": fruit["harmonised_variety"],
                    "channel": channel,
                    "wavelength_nm": WAVELENGTHS[channel],
                    "fruit_mean_intensity": fruit[column],
                    "other_variety_fruit_count": len(cohort),
                    "other_variety_mean_intensity": cohort_mean,
                    "other_variety_standard_deviation": cohort_std,
                    "z_score_vs_other_fruits_in_variety": z_score,
                }
            )

        valid_scores = [(channel, score) for channel, score in z_scores if pd.notna(score)]
        if valid_scores:
            max_channel, max_score = max(valid_scores, key=lambda item: abs(item[1]))
            median_abs_score = float(np.median([abs(score) for _, score in valid_scores]))
        else:
            max_channel, max_score, median_abs_score = None, np.nan, np.nan

        context_records.append(
            {
                "fruit_group_id": fruit["fruit_group_id"],
                "spectral_profile_median_absolute_z": median_abs_score,
                "spectral_profile_max_absolute_z": abs(max_score) if pd.notna(max_score) else np.nan,
                "most_unusual_spectral_channel": max_channel,
                "most_unusual_spectral_wavelength_nm": WAVELENGTHS[max_channel] if max_channel else np.nan,
                "most_unusual_spectral_z_score": max_score,
                "comparison_fruits_in_variety": len(cohort),
            }
        )

    return pd.DataFrame(profile_records), pd.DataFrame(context_records)


# Combine sample metadata, reference information, reading variability, and subsample differences for each fruit.
def create_fruit_summary(top_fruits, raw_model, reading_summary, features, od_summary, spectral_context):
    sample_data = raw_model[raw_model["fruit_group_id"].isin(top_fruits["fruit_group_id"])].copy()
    sample_data = sample_data.merge(reading_summary, on=["fruit_group_id", "source_filename"], how="left")

    feature_columns = [
        column for column in [
            "source_filename", "od_valid_channels", "od_invalid_channels", "od_valid_fraction", "od_status",
            "white_reference_within_24h",
        ] if column in features.columns
    ]
    if len(feature_columns) > 1:
        sample_data = sample_data.merge(features[feature_columns], on="source_filename", how="left")

    od_columns = [
        column for column in [
            "source_filename", "minimum_od", "maximum_od", "mean_od", "od_range",
            "extreme_channel_count", "minimum_od_wavelength", "maximum_od_wavelength",
        ] if column in od_summary.columns
    ]
    if len(od_columns) > 1:
        sample_data = sample_data.merge(od_summary[od_columns], on="source_filename", how="left")

    sample_summary_records = []

    for fruit_id, group in sample_data.groupby("fruit_group_id"):
        channel_spreads = {}
        if len(group) > 1:
            for channel in CHANNELS:
                values = group[f"mean_{channel}"].astype(float)
                denominator = values.abs().mean()
                channel_spreads[channel] = (
                    (values.max() - values.min()) / denominator * 100
                    if denominator > 0 else np.nan
                )
        valid_spreads = {channel: value for channel, value in channel_spreads.items() if pd.notna(value)}
        if valid_spreads:
            max_spread_channel = max(valid_spreads, key=valid_spreads.get)
            median_spread = float(np.median(list(valid_spreads.values())))
            max_spread = float(valid_spreads[max_spread_channel])
        else:
            max_spread_channel, median_spread, max_spread = None, np.nan, np.nan

        max_cv_idx = group["max_channel_cv_percent"].astype(float).idxmax() if group["max_channel_cv_percent"].notna().any() else None
        max_cv_sample = group.loc[max_cv_idx] if max_cv_idx is not None else None
        note_values = sorted({note for value in group.get("notes", pd.Series(dtype=str)).dropna() for note in str(value).split(" | ") if note})
        reference_files = sorted(group["white_reference_filename"].dropna().astype(str).unique())
        reference_statuses = sorted(group["white_reference_status"].dropna().astype(str).unique())

        sample_summary_records.append(
            {
                "fruit_group_id": fruit_id,
                "subsample_count": len(group),
                "subsample_brix_min": group["brix_value"].min(),
                "subsample_brix_max": group["brix_value"].max(),
                "subsample_brix_range": group["brix_value"].max() - group["brix_value"].min(),
                "n_readings_min": group["n_readings"].min(),
                "n_readings_max": group["n_readings"].max(),
                "device_ids": ";".join(sorted(group["device_id"].dropna().astype(str).unique())),
                "channel_ids": ";".join(sorted(group["channel_id"].dropna().astype(str).unique())),
                "reference_statuses": ";".join(reference_statuses),
                "reference_files": " | ".join(reference_files),
                "reference_gap_min_hours": group["white_reference_gap_hours"].min(),
                "reference_gap_median_hours": safe_median(group["white_reference_gap_hours"]),
                "reference_gap_max_hours": group["white_reference_gap_hours"].max(),
                "subsample_received_start": group["received_at_start"].min(),
                "subsample_received_end": group["received_at_end"].max(),
                "original_files_found": int(group["file_found"].fillna(False).sum()),
                "median_within_reading_channel_cv_percent": safe_median(group["median_channel_cv_percent"]),
                "maximum_within_reading_channel_cv_percent": group["max_channel_cv_percent"].max(),
                "maximum_cv_channel": max_cv_sample["max_cv_channel"] if max_cv_sample is not None else None,
                "maximum_cv_source_filename": max_cv_sample["source_filename"] if max_cv_sample is not None else None,
                "total_zero_spectral_readings": group["total_zero_readings"].fillna(0).sum(),
                "zero_reading_channels": ";".join(sorted({channel for value in group["channels_with_zero_readings"].dropna() for channel in str(value).split(";") if channel})),
                "median_between_subsample_channel_spread_percent": median_spread,
                "maximum_between_subsample_channel_spread_percent": max_spread,
                "maximum_between_subsample_spread_channel": max_spread_channel,
                "sample_notes": " | ".join(note_values),
                "median_od_mean": safe_median(group["mean_od"]) if "mean_od" in group else np.nan,
                "minimum_od_across_subsamples": group["minimum_od"].min() if "minimum_od" in group else np.nan,
                "maximum_od_across_subsamples": group["maximum_od"].max() if "maximum_od" in group else np.nan,
                "maximum_extreme_od_channel_count": group["extreme_channel_count"].max() if "extreme_channel_count" in group else np.nan,
                "od_valid_fraction_min": group["od_valid_fraction"].min() if "od_valid_fraction" in group else np.nan,
            }
        )

    fruit_summary = top_fruits.merge(pd.DataFrame(sample_summary_records), on="fruit_group_id", how="left")
    fruit_summary = fruit_summary.merge(spectral_context, on="fruit_group_id", how="left")
    fruit_summary = fruit_summary.sort_values("absolute_aware_error", ascending=False)

    return fruit_summary, sample_data


# Save the high-error summary and the supporting subsample and channel-level diagnostics.
def save_outputs(fruit_summary, sample_data, channel_variability, spectral_profile):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fruit_summary_path = OUTPUT_DIR / "high_error_fruit_summary.csv"
    subsample_path = OUTPUT_DIR / "high_error_subsample_details.csv"
    channel_path = OUTPUT_DIR / "high_error_channel_variability.csv"
    profile_path = OUTPUT_DIR / "high_error_spectral_profile.csv"

    fruit_summary.to_csv(fruit_summary_path, index=False)
    sample_data.to_csv(subsample_path, index=False)
    channel_variability.to_csv(channel_path, index=False)
    spectral_profile.to_csv(profile_path, index=False)

    print("\nTOP 20 HIGH-ERROR PHYSICAL FRUITS")
    print("---------------------------------")
    display_columns = [
        "fruit_group_id", "harmonised_variety", "brix_actual", "aware_prediction",
        "aware_error", "subsample_count", "reference_gap_median_hours",
        "maximum_within_reading_channel_cv_percent", "maximum_cv_channel",
        "total_zero_spectral_readings", "sample_notes",
    ]
    available_columns = [column for column in display_columns if column in fruit_summary.columns]
    print(fruit_summary[available_columns].round(3).to_string(index=False))

    print("\nSAVED DIAGNOSTIC FILES")
    print("----------------------")
    for path in [fruit_summary_path, subsample_path, channel_path, profile_path]:
        print(path)


# Run the high-error fruit investigation.
def main():
    details, raw_model, features, od_summary = load_inputs()
    top_fruits = select_worst_fruits(details)
    reading_summary, channel_variability = analyse_original_readings(raw_model, top_fruits)
    spectral_profile, spectral_context = calculate_variety_spectral_context(raw_model, top_fruits)
    fruit_summary, sample_data = create_fruit_summary(
        top_fruits,
        raw_model,
        reading_summary,
        features,
        od_summary,
        spectral_context,
    )
    save_outputs(fruit_summary, sample_data, channel_variability, spectral_profile)


if __name__ == "__main__":
    main()
