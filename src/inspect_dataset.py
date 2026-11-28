import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "Project_Datasets"

EXPECTED_FOLDERS = ["Guava", "Mango", "reference"]

# Find the dataset folders
def find_dataset_folders():

    found_folders = {}

    for folder_name in EXPECTED_FOLDERS:
        matches = [
            path
            for path in DATASET_ROOT.rglob("*")
            if path.is_dir() and path.name.lower() == folder_name.lower()
        ]

        if matches:
            found_folders[folder_name] = matches[0]
        else:
            found_folders[folder_name] = None

    return found_folders

# Get all CSV files including inside the subfolders
def count_csv_files(folder):

    if folder is None:
        return 0

    return sum(
        1 for file in folder.rglob("*.csv")
        if file.is_file()
    )


# Get info from the CSV file
def inspect_csv(file_path):

    print("\n" + "=" * 70)
    print(f"FILE: {file_path.name}")
    print("=" * 70)

    try:
        with file_path.open(
            mode="r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.reader(file)

            headers = next(reader, None)

            if headers is None:
                print("The file is empty.")
                return

            row_count = 0
            sample_rows = []

            for row in reader:
                row_count += 1

                if len(sample_rows) < 3:
                    sample_rows.append(row)

            print(f"\nNumber of columns: {len(headers)}")
            print(f"Number of data rows: {row_count}")

            print("\nColumn names:")
            for index, header in enumerate(headers, start=1):
                print(f"{index}. {header}")

            print("\nFirst three data rows:")

            for row in sample_rows:
                print(row)

    except (UnicodeDecodeError, csv.Error, OSError) as error:
        print(f"Could not inspect this file: {error}")


def main():

    print("=" * 10)
    print("DATASET INSPECTION")
    print("=" * 10)

    folders = find_dataset_folders()
    print("-" * 10)

    for folder_name, folder_path in folders.items():

        if folder_path is None:
            print(f"{folder_name}: NOT FOUND")
            continue

        csv_count = count_csv_files(folder_path)

        print(f"{folder_name}:")
        print(f"  Location: {folder_path}")
        print(f"  CSV files: {csv_count}")

    # Inspect one representative CSV from each folder
    print("\n\nREPRESENTATIVE CSV INSPECTION")

    for folder_name, folder_path in folders.items():

        if folder_path is None:
            continue

        csv_files = sorted(folder_path.rglob("*.csv"))

        if not csv_files:
            print(f"\nNo CSV files found in {folder_name}.")
            continue

        inspect_csv(csv_files[0])

    print("\n\n End of inspection.")


if __name__ == "__main__":
    main()
