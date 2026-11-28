
import csv
import math
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "Project_Datasets"

EXPECTED_FOLDERS = ["Guava", "Mango", "reference"]

SPECTRAL_COLUMNS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "R",
    "I", "S", "J", "T", "U", "V", "W", "K", "L"
]

FRUIT_REQUIRED_COLUMNS = [
    "sample_id",
    "variant",
    "sub_sample_number",
    "brix_value",
    "received_at",
    "channel_id",
    "device_id"
]

REFERENCE_REQUIRED_COLUMNS = [
    "received_at",
    "channel_id",
    "device_id"
]

EXPECTED_READING_COUNT = 30
BRIX_TOLERANCE = 0.000001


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


# Get all CSV files including inside subfolders
def get_csv_files(folder):
    if folder is None:
        return []

    return sorted(
        file for file in folder.rglob("*.csv")
        if file.is_file()
    )


# Convert a value to a finite number
def parse_number(value):
    try:
        number = float(value)

        if not math.isfinite(number):
            return None

        return number

    except (ValueError, TypeError):
        return None


# Check whether a timestamp is valid
def parse_timestamp(value):
    try:
        return datetime.fromisoformat(value.strip())
    except (ValueError, TypeError, AttributeError):
        return None


# Inspect and validate one CSV file
def inspect_csv(file_path, folder_type):
    result = {
        "file": file_path.name,
        "folder": folder_type,
        "rows": 0,
        "errors": [],
        "warnings": [],
        "info": [],
        "zero_counts": Counter(),
        "negative_counts": Counter(),
        "invalid_counts": Counter(),
        "timestamps": [],
        "brix_values": [],
        "varieties": set()
    }

    try:
        with file_path.open(
            mode="r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            if not reader.fieldnames:
                result["errors"].append("Missing CSV header.")
                return result

            headers = reader.fieldnames

            # Check for duplicate column names
            duplicate_headers = [
                header for header, count in Counter(headers).items()
                if count > 1
            ]

            if duplicate_headers:
                result["errors"].append(
                    f"Duplicate column names: {duplicate_headers}"
                )

            # Select required columns based on file type
            if folder_type.lower() == "reference":
                required_columns = REFERENCE_REQUIRED_COLUMNS
            else:
                required_columns = FRUIT_REQUIRED_COLUMNS

            missing_columns = [
                column for column in required_columns + SPECTRAL_COLUMNS
                if column not in headers
            ]

            if missing_columns:
                result["errors"].append(
                    f"Missing required columns: {missing_columns}"
                )

            # Stable metadata should not change between readings
            metadata_columns = [
                "channel_id",
                "device_id"
            ]

            if folder_type.lower() != "reference":
                metadata_columns.extend([
                    "sample_id",
                    "variant",
                    "sub_sample_number"
                ])

            metadata_values = defaultdict(set)

            if "brix_value" in headers:
                metadata_values["brix_value"] = set()

            # Read every data row
            for row in reader:
                result["rows"] += 1

                # Check stable metadata
                for column in metadata_columns:
                    value = row.get(column, "")

                    if value is not None and value.strip():
                        metadata_values[column].add(value.strip())

                # Brix is a target only for fruit samples
                if folder_type.lower() != "reference":
                    brix_value = parse_number(row.get("brix_value"))

                    if brix_value is None:
                        result["errors"].append(
                            "Missing or invalid Brix value."
                        )
                    else:
                        result["brix_values"].append(brix_value)

                    variety = row.get("variant", "").strip()

                    if variety:
                        result["varieties"].add(variety)

                # Timestamp values are expected to vary between readings
                timestamp_value = row.get("received_at", "")
                timestamp = parse_timestamp(timestamp_value)

                if timestamp is None:
                    result["warnings"].append(
                        "Missing or invalid received_at timestamp."
                    )
                else:
                    result["timestamps"].append(timestamp)

                # Validate spectral values
                for column in SPECTRAL_COLUMNS:
                    if column not in headers:
                        continue

                    value = row.get(column, "")
                    number = parse_number(value)

                    if number is None:
                        result["invalid_counts"][column] += 1
                    elif number == 0:
                        result["zero_counts"][column] += 1
                    elif number < 0:
                        result["negative_counts"][column] += 1

            # Check stable metadata consistency
            for column, values in metadata_values.items():
                if len(values) > 1:
                    result["errors"].append(
                        f"Inconsistent metadata in {column}: "
                        f"{sorted(values)}"
                    )

            # Check Brix consistency within a fruit sample
            if folder_type.lower() != "reference":
                unique_brix = result["brix_values"]

                if unique_brix:
                    minimum_brix = min(unique_brix)
                    maximum_brix = max(unique_brix)

                    if maximum_brix - minimum_brix > BRIX_TOLERANCE:
                        result["errors"].append(
                            "Brix values are not constant within the file: "
                            f"minimum={minimum_brix}, "
                            f"maximum={maximum_brix}"
                        )

            # Check reading count
            if result["rows"] != EXPECTED_READING_COUNT:
                result["warnings"].append(
                    f"Expected {EXPECTED_READING_COUNT} readings, "
                    f"found {result['rows']}."
                )

            # Report timestamp span instead of requiring identical values
            if result["timestamps"]:
                earliest = min(result["timestamps"])
                latest = max(result["timestamps"])

                result["info"].append(
                    f"Timestamp span: {earliest.isoformat()} "
                    f"to {latest.isoformat()}"
                )

            # Report spectral anomalies
            for column, count in result["zero_counts"].items():
                result["warnings"].append(
                    f"{column}: {count} zero-intensity readings."
                )

            for column, count in result["negative_counts"].items():
                result["warnings"].append(
                    f"{column}: {count} negative-intensity readings."
                )

            for column, count in result["invalid_counts"].items():
                result["errors"].append(
                    f"{column}: {count} missing or non-finite "
                    "spectral values."
                )

            # Check for empty files
            if result["rows"] == 0:
                result["errors"].append("CSV contains no data rows.")

    except (UnicodeDecodeError, csv.Error, OSError) as error:
        result["errors"].append(f"Could not read file: {error}")

    return result


# Validate all files in one folder
def validate_folder(folder_name, folder_path):
    print("\n" + "=" * 10)
    print(f"VALIDATING: {folder_name.upper()}")
    print("=" * 10)

    csv_files = get_csv_files(folder_path)

    folder_results = []

    for file_path in csv_files:
        result = inspect_csv(file_path, folder_name)
        folder_results.append(result)

    return folder_results


# Print issues for files that need attention
def print_attention_files(results):
    print("\n\n" + "=" * 10)
    print("FILES REQUIRING ATTENTION")
    print("=" * 10)

    files_with_issues = [
        result for result in results
        if result["errors"] or result["warnings"]
    ]

    if not files_with_issues:
        print("\nNo files require attention.")
        return

    for result in files_with_issues:
        print(f"\nFile: {result['file']}")
        print(f"Folder: {result['folder']}")
        print(f"Readings: {result['rows']}")

        for error in result["errors"]:
            print(f"  [ERROR] {error}")

        for warning in result["warnings"]:
            print(f"  [WARNING] {warning}")


# Print overall validation summary
def print_summary(results):
    print("\n\n" + "=" * 10)
    print("OVERALL VALIDATION SUMMARY")
    print("=" * 10)

    total_files = len(results)
    total_rows = sum(result["rows"] for result in results)

    total_errors = sum(
        len(result["errors"]) for result in results
    )

    total_warnings = sum(
        len(result["warnings"]) for result in results
    )

    for folder_name in EXPECTED_FOLDERS:
        folder_results = [
            result for result in results
            if result["folder"].lower() == folder_name.lower()
        ]

        if not folder_results:
            continue

        files_with_errors = sum(
            1 for result in folder_results if result["errors"]
        )

        files_with_warnings = sum(
            1 for result in folder_results if result["warnings"]
        )

        folder_rows = sum(
            result["rows"] for result in folder_results
        )

        print(f"\n{folder_name}:")
        print(f"  CSV files: {len(folder_results)}")
        print(f"  Total readings: {folder_rows}")
        print(f"  Files with errors: {files_with_errors}")
        print(f"  Files with warnings: {files_with_warnings}")

    print("\n" + "-" * 10)
    print(f"Total CSV files: {total_files}")
    print(f"Total readings: {total_rows}")
    print(f"Total errors: {total_errors}")
    print(f"Total warnings: {total_warnings}")

    # Aggregate spectral anomalies by channel
    zero_totals = Counter()
    negative_totals = Counter()
    invalid_totals = Counter()

    for result in results:
        zero_totals.update(result["zero_counts"])
        negative_totals.update(result["negative_counts"])
        invalid_totals.update(result["invalid_counts"])

    print("\nSPECTRAL VALUE SUMMARY")

    print("\nZero-intensity readings:")
    if zero_totals:
        for channel, count in sorted(zero_totals.items()):
            print(f"  {channel}: {count}")
    else:
        print("  None")

    print("\nNegative-intensity readings:")
    if negative_totals:
        for channel, count in sorted(negative_totals.items()):
            print(f"  {channel}: {count}")
    else:
        print("  None")

    print("\nMissing / non-finite spectral readings:")
    if invalid_totals:
        for channel, count in sorted(invalid_totals.items()):
            print(f"  {channel}: {count}")
    else:
        print("  None")


def main():
    print("=" * 10)
    print("DATASET VALIDATION")
    print("=" * 10)

    if not DATASET_ROOT.exists():
        print(f"\nDataset folder not found: {DATASET_ROOT}")
        return

    folders = find_dataset_folders()
    all_results = []

    for folder_name, folder_path in folders.items():
        if folder_path is None:
            print(f"\n{folder_name}: NOT FOUND")
            continue

        folder_results = validate_folder(
            folder_name,
            folder_path
        )

        all_results.extend(folder_results)

    print_attention_files(all_results)
    print_summary(all_results)

    print("\n\nEnd of validation.")


if __name__ == "__main__":
    main()
