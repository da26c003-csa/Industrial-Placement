
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "subsample_spectral_features.csv"
)
PLOT_FOLDER = PROJECT_ROOT / "outputs" / "plots"
SPECTRAL_CHANNELS = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "R", "I", "S", "J",
    "T", "U", "V", "W", "K", "L"
]
WAVELENGTHS = [
    410, 435, 460, 485, 510, 535,
    560, 585, 610, 645, 680, 705,
    730, 760, 810, 860, 900, 940
]


def read_dataset():
    """Read the processed spectral feature dataset."""

    with open(
        INPUT_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)
        return list(reader)


def get_number(value):
    """Convert a CSV value to float, returning None if invalid."""

    try:
        number = float(value)

        if not (number == number):
            return None

        return number

    except (TypeError, ValueError):
        return None


def calculate_group_means(rows, column_prefix):
    """Calculate average spectra separately for each fruit type."""

    grouped = defaultdict(list)

    for row in rows:
        fruit_type = row["fruit_type"]

        spectrum = [
            get_number(row[f"{column_prefix}{channel}"])
            for channel in SPECTRAL_CHANNELS
        ]

        if all(value is not None for value in spectrum):
            grouped[fruit_type].append(spectrum)

    group_means = {}

    for fruit_type, spectra in grouped.items():

        group_means[fruit_type] = [
            sum(spectrum[index] for spectrum in spectra)
            / len(spectra)
            for index in range(len(SPECTRAL_CHANNELS))
        ]

    return grouped, group_means


def plot_spectra(rows, column_prefix, title, y_label, filename):
    """
    Plot individual subsample spectra and the mean spectrum
    for each fruit type.
    """

    grouped, group_means = calculate_group_means(
        rows,
        column_prefix
    )

    plt.figure(figsize=(12, 7))

    for fruit_type, spectra in grouped.items():

        for spectrum in spectra:
            plt.plot(
                WAVELENGTHS,
                spectrum,
                alpha=0.12,
                linewidth=0.8
            )

        plt.plot(
            WAVELENGTHS,
            group_means[fruit_type],
            linewidth=2.5,
            marker="o",
            label=f"{fruit_type} mean (n={len(spectra)})"
        )

    plt.title(title)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel(y_label)
    plt.xticks(WAVELENGTHS, rotation=45)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOT_FOLDER / filename,
        dpi=300
    )

    plt.close()


def plot_brix_distribution(rows):
    """Compare Brix distributions across fruit varieties."""

    grouped = defaultdict(list)

    for row in rows:

        brix = get_number(row["brix_value"])

        if brix is not None:
            label = (
                f"{row['fruit_type']} - "
                f"{row['harmonised_variety']}"
            )

            grouped[label].append(brix)

    labels = sorted(grouped.keys())
    values = [grouped[label] for label in labels]

    plt.figure(figsize=(13, 7))

    plt.boxplot(
        values,
        tick_labels=labels,
        showmeans=True
    )

    plt.title("Brix Distribution by Fruit Variety")
    plt.xlabel("Fruit variety")
    plt.ylabel("Brix (°Brix)")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_FOLDER / "brix_distribution_by_variety.png",
        dpi=300
    )

    plt.close()


def plot_reference_age(rows):
    """Plot the time gap between sample and white reference."""

    gaps = []

    for row in rows:

        if row["white_reference_status"] != "matched":
            continue

        gap = get_number(row["white_reference_gap_hours"])

        if gap is not None:
            gaps.append(gap / 24)

    plt.figure(figsize=(10, 6))

    plt.hist(gaps, bins=25, edgecolor="black")

    plt.axvline(
        1,
        linestyle="--",
        linewidth=2,
        label="24-hour threshold"
    )

    plt.axvline(
        14,
        linestyle="--",
        linewidth=2,
        label="14-day threshold"
    )

    plt.title("White Reference Age Distribution")
    plt.xlabel("Time between reference and sample (days)")
    plt.ylabel("Number of subsamples")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOT_FOLDER / "white_reference_age_distribution.png",
        dpi=300
    )

    plt.close()


def print_dataset_summary(rows):
    """Print basic dataset statistics."""

    fruit_counts = defaultdict(int)
    variety_counts = defaultdict(int)

    brix_values = []

    for row in rows:

        fruit_counts[row["fruit_type"]] += 1

        variety = (
            f"{row['fruit_type']} - "
            f"{row['harmonised_variety']}"
        )

        variety_counts[variety] += 1

        brix = get_number(row["brix_value"])

        if brix is not None:
            brix_values.append(brix)

    print("\nEDA DATASET SUMMARY")
    print("-------------------")

    print(f"Total subsamples: {len(rows)}")

    print("\nFruit type counts:")

    for fruit_type, count in sorted(fruit_counts.items()):
        print(f"{fruit_type}: {count}")

    print("\nVariety counts:")

    for variety, count in sorted(variety_counts.items()):
        print(f"{variety}: {count}")

    print("\nBrix statistics:")

    print(f"Minimum: {min(brix_values):.2f}")
    print(f"Maximum: {max(brix_values):.2f}")
    print(
        f"Mean: {sum(brix_values) / len(brix_values):.2f}"
    )


def main():

    PLOT_FOLDER.mkdir(parents=True, exist_ok=True)

    rows = read_dataset()

    print_dataset_summary(rows)

    print("\nGenerating plots...")

    plot_spectra(
        rows,
        "mean_",
        "Raw Mean Spectra by Fruit Type",
        "Mean spectral intensity",
        "raw_spectra_by_fruit_type.png"
    )

    plot_spectra(
        rows,
        "od_",
        "White-Referenced Spectra by Fruit Type",
        "Optical density",
        "white_referenced_spectra_by_fruit_type.png"
    )

    plot_brix_distribution(rows)

    plot_reference_age(rows)

    print("\nEDA plots saved to:")
    print(PLOT_FOLDER)


if __name__ == "__main__":
    main()
