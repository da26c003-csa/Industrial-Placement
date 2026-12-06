
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "modeling"

DATASETS = {
    "raw_intensity": "modeling_raw_intensity.csv",
    "white_referenced": "modeling_white_referenced.csv",
    "recent_reference": "modeling_recent_reference.csv",
}


# Loads and validates the three prepared modelling datasets.
def load_datasets():
    datasets = {}

    for dataset_name, filename in DATASETS.items():
        file_path = PROCESSED_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(f"Missing dataset: {file_path}")

        frame = pd.read_csv(file_path)

        required_columns = {"source_filename", "fruit_group_id"}
        missing_columns = required_columns - set(frame.columns)

        if missing_columns:
            raise ValueError(
                f"{dataset_name} is missing columns: {sorted(missing_columns)}"
            )

        if frame["source_filename"].isna().any():
            raise ValueError(f"{dataset_name} contains missing source filenames.")

        if frame["fruit_group_id"].isna().any():
            raise ValueError(f"{dataset_name} contains missing fruit group IDs.")

        frame["source_filename"] = frame["source_filename"].astype(str)
        frame["fruit_group_id"] = frame["fruit_group_id"].astype(str)

        if frame["source_filename"].duplicated().any():
            raise ValueError(f"{dataset_name} contains duplicate source filenames.")

        datasets[dataset_name] = frame

    return datasets


# Creates one deterministic fold assignment for every physical fruit.
def create_group_fold_mapping(raw_dataset, n_splits=5):
    groups = raw_dataset["fruit_group_id"]

    if groups.nunique() < n_splits:
        raise ValueError(
            f"At least {n_splits} physical fruits are required."
        )

    splitter = GroupKFold(n_splits=n_splits)
    fold_records = []

    for fold_number, (_, validation_indices) in enumerate(
        splitter.split(
            X=np.zeros((len(raw_dataset), 1)),
            groups=groups
        ),
        start=1
    ):
        validation_groups = groups.iloc[validation_indices].unique()

        for fruit_group_id in validation_groups:
            fold_records.append({
                "fruit_group_id": fruit_group_id,
                "fold": fold_number
            })

    mapping = pd.DataFrame(fold_records)

    if mapping["fruit_group_id"].duplicated().any():
        raise ValueError("A physical fruit was assigned to multiple folds.")

    if len(mapping) != groups.nunique():
        raise ValueError("Not every physical fruit received a fold assignment.")

    return mapping


# Applies the shared physical-fruit assignments to every modelling dataset.
def assign_dataset_folds(datasets, fold_mapping):
    raw_groups = set(fold_mapping["fruit_group_id"])
    assignments = []

    for dataset_name, frame in datasets.items():
        dataset_groups = set(frame["fruit_group_id"])

        unknown_groups = dataset_groups - raw_groups

        if unknown_groups:
            raise ValueError(
                f"{dataset_name} contains fruit groups absent from raw intensity."
            )

        assigned = frame[
            ["source_filename", "fruit_group_id"]
        ].merge(
            fold_mapping,
            on="fruit_group_id",
            how="left",
            validate="many_to_one"
        )

        if assigned["fold"].isna().any():
            raise ValueError(f"{dataset_name} has unassigned physical fruits.")

        assigned.insert(0, "dataset", dataset_name)

        assignments.append(assigned)

    result = pd.concat(assignments, ignore_index=True)

    group_fold_counts = result.groupby(
        ["dataset", "fruit_group_id"]
    )["fold"].nunique()

    if (group_fold_counts != 1).any():
        raise ValueError("A physical fruit appears in multiple folds.")

    return result


# Summarises the sample and physical-fruit counts in each dataset fold.
def create_fold_summary(assignments):
    return (
        assignments.groupby(["dataset", "fold"])
        .agg(
            samples=("source_filename", "count"),
            physical_fruits=("fruit_group_id", "nunique")
        )
        .reset_index()
        .sort_values(["dataset", "fold"])
    )


# Saves the shared fold mapping and dataset-specific sample assignments.
def save_fold_outputs(fold_mapping, assignments, summary):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fold_mapping.to_csv(
        OUTPUT_DIR / "outer_fold_group_mapping.csv",
        index=False
    )

    assignments.to_csv(
        OUTPUT_DIR / "outer_fold_assignments.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "outer_fold_summary.csv",
        index=False
    )


# Runs the shared experimental fold preparation.
def main():
    datasets = load_datasets()

    raw_dataset = datasets["raw_intensity"]

    fold_mapping = create_group_fold_mapping(raw_dataset)

    assignments = assign_dataset_folds(datasets, fold_mapping)

    summary = create_fold_summary(assignments)

    save_fold_outputs(fold_mapping, assignments, summary)

    print("SHARED EXPERIMENT FOLDS CREATED")
    print("--------------------------------")
    print(f"Raw samples: {len(raw_dataset)}")
    print(f"Physical fruits: {raw_dataset['fruit_group_id'].nunique()}")
    print(f"Number of folds: {fold_mapping['fold'].nunique()}")
    print("\nFold summary:")
    print(summary.to_string(index=False))
    print("\nSaved:")
    print("outputs/modeling/outer_fold_group_mapping.csv")
    print("outputs/modeling/outer_fold_assignments.csv")
    print("outputs/modeling/outer_fold_summary.csv")


if __name__ == "__main__":
    main()
