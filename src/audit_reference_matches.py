
import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "subsample_reference_matches.csv"
)

OUTPUT_FOLDER = PROJECT_ROOT / "outputs" / "metrics"
SUMMARY_FILE = OUTPUT_FOLDER / "reference_audit_summary.csv"
DETAIL_FILE = OUTPUT_FOLDER / "reference_audit_details.csv"


def read_dataset():
    with open(INPUT_FILE, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader)


def classify_gap(gap_hours):
    if gap_hours == "":
        return "unmatched"

    gap_days = float(gap_hours) / 24

    if gap_days > 14:
        return "over_14_days"
    elif gap_days > 7:
        return "over_7_days"
    elif gap_days > 1:
        return "over_24_hours"

    return "within_24_hours"


def audit_references(rows):
    grouped = defaultdict(list)
    detailed_rows = []

    for row in rows:

        status = row["white_reference_status"]

        if status == "matched":
            filename = row["white_reference_filename"]
            gap_hours = row["white_reference_gap_hours"]

            grouped[filename].append(row)

            gap_category = classify_gap(gap_hours)

        else:
            filename = "UNMATCHED"
            gap_hours = ""
            gap_category = "unmatched"

        detail = row.copy()
        detail["reference_gap_category"] = gap_category

        detailed_rows.append(detail)

    return grouped, detailed_rows


def save_details(rows):
    if not rows:
        return

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())

    with open(DETAIL_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_summary(grouped, detailed_rows):
    summary_rows = []

    for filename, samples in grouped.items():

        gaps = [
            float(row["white_reference_gap_hours"]) / 24
            for row in samples
        ]

        summary_rows.append({
            "reference_filename": filename,
            "samples_using_reference": len(samples),
            "minimum_gap_days": round(min(gaps), 3),
            "median_gap_days": round(sorted(gaps)[len(gaps) // 2], 3),
            "maximum_gap_days": round(max(gaps), 3),
            "over_24_hours": sum(gap > 1 for gap in gaps),
            "over_7_days": sum(gap > 7 for gap in gaps),
            "over_14_days": sum(gap > 14 for gap in gaps)
        })

    unmatched = [
        row for row in detailed_rows
        if row["white_reference_status"] == "unmatched"
    ]

    summary_rows.append({
        "reference_filename": "UNMATCHED",
        "samples_using_reference": len(unmatched),
        "minimum_gap_days": "",
        "median_gap_days": "",
        "maximum_gap_days": "",
        "over_24_hours": "",
        "over_7_days": "",
        "over_14_days": ""
    })

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    with open(SUMMARY_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summary_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary_rows)


def print_summary(grouped, detailed_rows):

    print("\nREFERENCE QUALITY AUDIT")
    print("-----------------------")

    print(f"Total subsamples: {len(detailed_rows)}")
    print(f"Matched: {sum(len(v) for v in grouped.values())}")

    unmatched = sum(
        row["white_reference_status"] == "unmatched"
        for row in detailed_rows
    )

    print(f"Unmatched: {unmatched}")

    categories = defaultdict(int)

    for row in detailed_rows:
        categories[row["reference_gap_category"]] += 1

    print("\nREFERENCE GAP DISTRIBUTION")

    for category in [
        "within_24_hours",
        "over_24_hours",
        "over_7_days",
        "over_14_days",
        "unmatched"
    ]:
        print(f"{category}: {categories[category]}")

    print("\nREFERENCE USAGE")

    for filename, samples in grouped.items():
        print(f"{filename}: {len(samples)} samples")


def main():

    rows = read_dataset()

    grouped, detailed_rows = audit_references(rows)

    save_details(detailed_rows)
    save_summary(grouped, detailed_rows)

    print_summary(grouped, detailed_rows)

    print("\nAudit files saved:")
    print(SUMMARY_FILE)
    print(DETAIL_FILE)


if __name__ == "__main__":
    main()
