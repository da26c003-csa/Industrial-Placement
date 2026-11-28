
import csv
from datetime import datetime
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANALYSIS_FILE = (
    PROJECT_ROOT / "data" / "processed" / "subsample_analysis_raw.csv"
)

REFERENCE_FOLDER = (
    PROJECT_ROOT
    / "Project_Datasets"
    / "organized_fruit_csvs"
    / "reference"
)

OUTPUT_FOLDER = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_FOLDER / "subsample_reference_matches.csv"


# Spectral channels in the correct wavelength order
SPECTRAL_CHANNELS = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "R", "I", "S", "J",
    "T", "U", "V", "W", "K", "L"
]


def parse_timestamp(value):
    """Convert an ISO timestamp into a datetime object."""
    return datetime.fromisoformat(value)


def read_reference_file(file_path):
    """
    Read one reference CSV and calculate its average spectral
    intensity for each channel.
    """

    with open(file_path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        raise ValueError("Reference file is empty")

    device_ids = {row["device_id"] for row in rows}
    channel_ids = {row["channel_id"] for row in rows}

    if len(device_ids) != 1 or len(channel_ids) != 1:
        raise ValueError("Device or channel ID is inconsistent")

    timestamps = [
        parse_timestamp(row["received_at"])
        for row in rows
    ]

    reference = {
        "filename": file_path.name,
        "device_id": rows[0]["device_id"],
        "channel_id": rows[0]["channel_id"],
        "start": min(timestamps),
        "end": max(timestamps),
        "n_readings": len(rows)
    }

    for channel in SPECTRAL_CHANNELS:
        values = [float(row[channel]) for row in rows]

        reference[f"mean_{channel}"] = (
            sum(values) / len(values)
        )

    return reference


def load_white_references():
    """Load and average all white reference scans."""

    references = []

    reference_files = sorted(
        REFERENCE_FOLDER.glob("white_*.csv")
    )

    for file_path in reference_files:
        reference = read_reference_file(file_path)
        references.append(reference)

    print(f"White reference files loaded: {len(references)}")

    return references


def find_matching_white_reference(sample, references):
    """
    Find the latest white reference that:

    1. Uses the same device.
    2. Uses the same channel.
    3. Finished before the fruit sample scan began.
    """

    sample_start = parse_timestamp(sample["received_at_start"])

    eligible_references = []

    for reference in references:

        same_device = (
            reference["device_id"] == sample["device_id"]
        )

        same_channel = (
            reference["channel_id"] == sample["channel_id"]
        )

        finished_before_sample = (
            reference["end"] <= sample_start
        )

        if (
            same_device
            and same_channel
            and finished_before_sample
        ):
            eligible_references.append(reference)

    if not eligible_references:
        return None

    # Select the most recent eligible reference scan.
    return max(
        eligible_references,
        key=lambda reference: reference["end"]
    )


def match_sample_references():
    """Match every fruit subsample to its eligible white reference."""

    references = load_white_references()

    with open(
        ANALYSIS_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)
        samples = list(reader)
        original_columns = reader.fieldnames

    if not samples:
        raise ValueError("Analysis dataset is empty")

    output_rows = []

    matched_count = 0
    unmatched_count = 0

    for sample in samples:

        reference = find_matching_white_reference(
            sample,
            references
        )

        output_row = sample.copy()

        if reference is None:

            unmatched_count += 1

            output_row["white_reference_status"] = "unmatched"
            output_row["white_reference_filename"] = ""
            output_row["white_reference_start"] = ""
            output_row["white_reference_end"] = ""
            output_row["white_reference_gap_hours"] = ""
            output_row["white_reference_n_readings"] = ""

            for channel in SPECTRAL_CHANNELS:
                output_row[f"white_mean_{channel}"] = ""

        else:

            matched_count += 1

            sample_start = parse_timestamp(
                sample["received_at_start"]
            )

            gap = sample_start - reference["end"]
            gap_hours = gap.total_seconds() / 3600

            output_row["white_reference_status"] = "matched"
            output_row["white_reference_filename"] = (
                reference["filename"]
            )
            output_row["white_reference_start"] = (
                reference["start"].isoformat()
            )
            output_row["white_reference_end"] = (
                reference["end"].isoformat()
            )
            output_row["white_reference_gap_hours"] = (
                round(gap_hours, 4)
            )
            output_row["white_reference_n_readings"] = (
                reference["n_readings"]
            )

            for channel in SPECTRAL_CHANNELS:
                output_row[f"white_mean_{channel}"] = (
                    reference[f"mean_{channel}"]
                )

        output_rows.append(output_row)

    # Preserve the original columns and append reference information.
    reference_columns = [
        "white_reference_status",
        "white_reference_filename",
        "white_reference_start",
        "white_reference_end",
        "white_reference_gap_hours",
        "white_reference_n_readings"
    ]

    reference_columns += [
        f"white_mean_{channel}"
        for channel in SPECTRAL_CHANNELS
    ]

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        fieldnames = original_columns + reference_columns

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(output_rows)

    print("\nREFERENCE MATCHING SUMMARY")
    print("---------------------------")
    print(f"Fruit subsamples processed: {len(samples)}")
    print(f"Matched: {matched_count}")
    print(f"Unmatched: {unmatched_count}")

    print(f"\nOutput saved to:\n{OUTPUT_FILE}")

    print("\nUNMATCHED SAMPLES")

    for row in output_rows:
        if row["white_reference_status"] == "unmatched":
            print(
                f"{row['source_filename']} | "
                f"Device: {row['device_id']} | "
                f"Channel: {row['channel_id']}"
            )


if __name__ == "__main__":
    match_sample_references()
