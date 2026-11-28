
import csv
import re
import math
from pathlib import Path
from collections import Counter
from statistics import mean
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "Project_Datasets"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "subsample_analysis_raw.csv"

EXPECTED_FOLDERS = ["Guava", "Mango"]

SPECTRAL_COLUMNS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "R",
    "I", "S", "J", "T", "U", "V", "W", "K", "L"
]

FILENAME_PATTERN = re.compile(
    r"^(?P<variety>.+)__fruit_"
    r"(?P<fruit_number>\d+)__subsample_"
    r"(?P<subsample_number>\d+)\.csv$",
    re.IGNORECASE
)


# Find the dataset folders
def find_dataset_folders():
    found_folders = {}

    for folder_name in EXPECTED_FOLDERS:
        matches = [
            path
            for path in DATASET_ROOT.rglob("*")
            if path.is_dir()
            and path.name.lower() == folder_name.lower()
        ]

        if matches:
            found_folders[folder_name] = matches[0]
        else:
            found_folders[folder_name] = None

    return found_folders


# Extract fruit information from the filename
def parse_filename(file_path, fruit_type):
    match = FILENAME_PATTERN.match(file_path.name)

    if not match:
        return None

    variety = match.group("variety")
    fruit_number = match.group("fruit_number")
    subsample_number = match.group("subsample_number")

    return {
        "fruit_type": fruit_type,
        "original_variety": variety,
        "fruit_number": fruit_number,
        "subsample_number": subsample_number,
        "fruit_group_id": f"{fruit_type}_{fruit_number}",
        "source_filename": file_path.name,
        "source_path": file_path
    }


# Harmonise known variety names
def harmonise_variety(original_variety, fruit_type):
    normalised = original_variety.strip().lower().replace("_", " ")

    if normalised in ["thailand", "thailand guava"]:
        return "Thai guava"

    if normalised == "totapuri 3":
        return "Totapuri"

    if fruit_type.lower() == "guava":
        if normalised in ["white", "white guava"]:
            return "White guava"

    return original_variety.replace("_", " ").strip()


# Convert a value to a finite number
def parse_number(value):
    try:
        number = float(value)

        if not math.isfinite(number):
            return None

        return number

    except (ValueError, TypeError):
        return None


# Read a fruit CSV and calculate its averaged spectrum
def process_sample_file(file_path, fruit_type):
    sample_info = parse_filename(file_path, fruit_type)

    if sample_info is None:
        raise ValueError(
            f"Filename does not match expected format: {file_path.name}"
        )

    with file_path.open(
        mode="r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {file_path.name}")

        required_columns = [
            "brix_value",
            "received_at",
            "device_id",
            "channel_id",
            "variant"
        ] + SPECTRAL_COLUMNS

        missing_columns = [
            column for column in required_columns
            if column not in reader.fieldnames
        ]

        if missing_columns:
            raise ValueError(
                f"{file_path.name} is missing columns: {missing_columns}"
            )

        rows = list(reader)

    if not rows:
        raise ValueError(f"No readings found in {file_path.name}")

    # Extract Brix values and check consistency
    brix_values = [
        parse_number(row["brix_value"])
        for row in rows
    ]

    if any(value is None for value in brix_values):
        raise ValueError(
            f"Missing or invalid Brix value in {file_path.name}"
        )

    if max(brix_values) - min(brix_values) > 0.000001:
        raise ValueError(
            f"Inconsistent Brix values in {file_path.name}"
        )

    brix_value = mean(brix_values)

    # Calculate mean intensity for each spectral channel
    averaged_spectrum = {}

    for column in SPECTRAL_COLUMNS:
        readings = [
            parse_number(row[column])
            for row in rows
        ]

        if any(value is None for value in readings):
            raise ValueError(
                f"Invalid spectral reading in {column} "
                f"of {file_path.name}"
            )

        averaged_spectrum[f"mean_{column}"] = mean(readings)

    # Extract timestamps
    timestamps = []

    for row in rows:
        try:
            timestamp = datetime.fromisoformat(
                row["received_at"].strip()
            )
        except (ValueError, TypeError, AttributeError):
            raise ValueError(
                f"Invalid timestamp in {file_path.name}"
            )

        timestamps.append(timestamp)

    earliest_timestamp = min(timestamps)
    latest_timestamp = max(timestamps)

    # Extract stable metadata
    metadata = {}

    for column in ["device_id", "channel_id", "variant"]:
        values = {
            row[column].strip()
            for row in rows
            if row[column] is not None
        }

        if len(values) != 1:
            raise ValueError(
                f"Inconsistent {column} in {file_path.name}: {values}"
            )

        metadata[column] = next(iter(values))

    # Build one analysis row for this subsample
    analysis_row = {
        "fruit_type": sample_info["fruit_type"],
        "fruit_group_id": sample_info["fruit_group_id"],
        "fruit_number": sample_info["fruit_number"],
        "subsample_number": sample_info["subsample_number"],
        "original_variety": sample_info["original_variety"],
        "harmonised_variety": harmonise_variety(
            sample_info["original_variety"],
            fruit_type
        ),
        "brix_value": brix_value,
        "n_readings": len(rows),
        "device_id": metadata["device_id"],
        "channel_id": metadata["channel_id"],
        "source_filename": sample_info["source_filename"],
        "received_at_start": earliest_timestamp.isoformat(),
        "received_at_end": latest_timestamp.isoformat()
    }

    analysis_row.update(averaged_spectrum)

    return analysis_row


# Process every fruit CSV
def build_analysis_dataset(folders):
    analysis_rows = []
    failed_files = []

    for fruit_type, folder_path in folders.items():

        if folder_path is None:
            print(f"\nWARNING: {fruit_type} folder not found.")
            continue

        csv_files = sorted(folder_path.rglob("*.csv"))

        for file_path in csv_files:
            try:
                analysis_row = process_sample_file(
                    file_path,
                    fruit_type
                )

                analysis_rows.append(analysis_row)

            except (ValueError, OSError, csv.Error) as error:
                failed_files.append({
                    "filename": file_path.name,
                    "error": str(error)
                })

    return analysis_rows, failed_files


# Save the analysis table
def save_analysis_dataset(analysis_rows):
    if not analysis_rows:
        print("\nNo analysis rows to save.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = list(analysis_rows[0].keys())

    with OUTPUT_FILE.open(
        mode="w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(analysis_rows)

    print(f"\nAnalysis dataset saved to:\n{OUTPUT_FILE}")


# Display a few sample rows
def display_examples(analysis_rows, number_of_examples=3):
    print("\nANALYSIS DATASET EXAMPLES")
    print("-" * 70)

    for row in analysis_rows[:number_of_examples]:
        print(f"\nFile: {row['source_filename']}")
        print(f"Fruit group: {row['fruit_group_id']}")
        print(f"Variety: {row['harmonised_variety']}")
        print(f"Brix: {row['brix_value']}")
        print(f"Readings averaged: {row['n_readings']}")

        print("Averaged spectrum:")

        for column in SPECTRAL_COLUMNS:
            print(
                f"  {column}: "
                f"{row[f'mean_{column}']:.6f}"
            )


# Print the dataset summary
def print_summary(analysis_rows, failed_files):
    print("\n" + "=" * 70)
    print("ANALYSIS DATASET SUMMARY")
    print("=" * 70)

    print(f"\nSuccessfully processed subsamples: {len(analysis_rows)}")
    print(f"Files that failed: {len(failed_files)}")

    fruit_counts = Counter(
        row["fruit_type"] for row in analysis_rows
    )

    print("\nSubsamples by fruit type:")

    for fruit_type, count in fruit_counts.items():
        print(f"  {fruit_type}: {count}")

    unique_fruits = {
        row["fruit_group_id"] for row in analysis_rows
    }

    print(f"\nUnique physical fruits: {len(unique_fruits)}")

    reading_counts = Counter(
        row["n_readings"] for row in analysis_rows
    )

    print("\nNumber of readings per subsample:")

    for reading_count, file_count in sorted(reading_counts.items()):
        print(f"  {reading_count} readings: {file_count} files")

    variety_counts = Counter(
        (row["fruit_type"], row["harmonised_variety"])
        for row in analysis_rows
    )

    print("\nSubsamples by harmonised variety:")

    for (fruit_type, variety), count in sorted(variety_counts.items()):
        print(f"  {fruit_type} - {variety}: {count}")

    if failed_files:
        print("\nFILES THAT FAILED PROCESSING:")

        for failed_file in failed_files:
            print(f"\n{failed_file['filename']}")
            print(f"  {failed_file['error']}")


def main():
    print("=" * 70)
    print("BUILDING RAW ANALYSIS DATASET")
    print("=" * 70)

    if not DATASET_ROOT.exists():
        print(f"\nDataset folder not found: {DATASET_ROOT}")
        return

    folders = find_dataset_folders()

    analysis_rows, failed_files = build_analysis_dataset(folders)

    print_summary(analysis_rows, failed_files)
    display_examples(analysis_rows)

    if not failed_files:
        save_analysis_dataset(analysis_rows)
    else:
        print(
            "\nDataset was not saved because some files failed. "
            "Review the errors before proceeding."
        )

    print("\n\nEnd of analysis dataset construction.")


if __name__ == "__main__":
    main()
