
import csv
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "subsample_reference_matches.csv"
)

OUTPUT_FOLDER = PROJECT_ROOT / "data" / "processed"

FULL_OUTPUT_FILE = (
    OUTPUT_FOLDER / "subsample_spectral_features.csv"
)

RECENT_OUTPUT_FILE = (
    OUTPUT_FOLDER / "subsample_spectral_features_recent_reference.csv"
)


# Correct wavelength mapping, in the required order.
SPECTRAL_CHANNELS = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "R", "I", "S", "J",
    "T", "U", "V", "W", "K", "L"
]

RECENT_REFERENCE_LIMIT_HOURS = 24


def parse_positive_number(value):
    """
    Convert a value to a finite positive float.

    Returns None when the value is missing, invalid,
    non-finite, zero or negative.
    """

    try:
        number = float(value)

        if not math.isfinite(number) or number <= 0:
            return None

        return number

    except (TypeError, ValueError):
        return None


def calculate_optical_density(sample_intensity, white_intensity):
    """
    Calculate white-referenced optical density:

    OD = -log10(sample intensity / white intensity)

    Both inputs must be positive.
    Negative optical density values are valid and retained.
    """

    sample_value = parse_positive_number(sample_intensity)
    white_value = parse_positive_number(white_intensity)

    if sample_value is None or white_value is None:
        return None

    return -math.log10(sample_value / white_value)


def process_sample(row):
    """Add white-referenced features and quality indicators."""

    valid_channels = 0
    invalid_channels = 0

    for channel in SPECTRAL_CHANNELS:

        sample_column = f"mean_{channel}"
        white_column = f"white_mean_{channel}"
        feature_column = f"od_{channel}"

        optical_density = calculate_optical_density(
            row.get(sample_column),
            row.get(white_column)
        )

        if optical_density is None:
            row[feature_column] = ""
            invalid_channels += 1

        else:
            row[feature_column] = optical_density
            valid_channels += 1

    row["od_valid_channels"] = valid_channels
    row["od_invalid_channels"] = invalid_channels

    row["od_valid_fraction"] = round(
        valid_channels / len(SPECTRAL_CHANNELS),
        4
    )

    if valid_channels == len(SPECTRAL_CHANNELS):
        row["od_status"] = "complete"

    elif valid_channels > 0:
        row["od_status"] = "partial"

    else:
        row["od_status"] = "unavailable"

    # Mark whether the reference is within the diagnostic
    # 24-hour window. This does not imply scientific validity.
    try:
        gap_hours = float(
            row["white_reference_gap_hours"]
        )

        within_limit = (
            row["white_reference_status"] == "matched"
            and 0 <= gap_hours <= RECENT_REFERENCE_LIMIT_HOURS
        )

    except (TypeError, ValueError):
        within_limit = False

    row["white_reference_within_24h"] = (
        "yes" if within_limit else "no"
    )

    return row


def save_dataset(rows, output_file, fieldnames):
    """Save processed rows to a CSV file."""

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    with open(
        INPUT_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)
        rows = list(reader)
        original_columns = reader.fieldnames

    if not rows:
        raise ValueError("Input dataset is empty")

    required_columns = [
        "white_reference_status",
        "white_reference_gap_hours"
    ]

    required_columns += [
        f"mean_{channel}"
        for channel in SPECTRAL_CHANNELS
    ]

    required_columns += [
        f"white_mean_{channel}"
        for channel in SPECTRAL_CHANNELS
    ]

    missing_columns = [
        column for column in required_columns
        if column not in original_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    processed_rows = [
        process_sample(row)
        for row in rows
    ]

    # Recent-reference sensitivity dataset.
    recent_rows = [
        row for row in processed_rows
        if row["white_reference_within_24h"] == "yes"
    ]

    feature_columns = [
        f"od_{channel}"
        for channel in SPECTRAL_CHANNELS
    ]

    additional_columns = feature_columns + [
        "od_valid_channels",
        "od_invalid_channels",
        "od_valid_fraction",
        "od_status",
        "white_reference_within_24h"
    ]

    fieldnames = original_columns + additional_columns

    save_dataset(
        processed_rows,
        FULL_OUTPUT_FILE,
        fieldnames
    )

    save_dataset(
        recent_rows,
        RECENT_OUTPUT_FILE,
        fieldnames
    )

    # Quality summary.
    complete = sum(
        row["od_status"] == "complete"
        for row in processed_rows
    )

    partial = sum(
        row["od_status"] == "partial"
        for row in processed_rows
    )

    unavailable = sum(
        row["od_status"] == "unavailable"
        for row in processed_rows
    )

    total_valid_features = sum(
        row["od_valid_channels"]
        for row in processed_rows
    )

    total_possible_features = (
        len(processed_rows) * len(SPECTRAL_CHANNELS)
    )

    print("\nSPECTRAL FEATURE CONSTRUCTION")
    print("-----------------------------")

    print(f"Total subsamples: {len(processed_rows)}")
    print(f"Recent-reference samples: {len(recent_rows)}")

    print("\nOPTICAL DENSITY QUALITY")
    print(f"Complete (18 channels): {complete}")
    print(f"Partial: {partial}")
    print(f"Unavailable: {unavailable}")

    print("\nFEATURE VALIDITY")
    print(f"Valid optical density values: {total_valid_features}")
    print(f"Possible values: {total_possible_features}")

    if total_possible_features > 0:
        validity = (
            total_valid_features / total_possible_features
        ) * 100

        print(f"Overall feature validity: {validity:.2f}%")

    print("\nOUTPUT FILES")
    print(FULL_OUTPUT_FILE)
    print(RECENT_OUTPUT_FILE)


if __name__ == "__main__":
    main()
