from pathlib import Path

import pandas as pd

from train_variety_aware_extra_trees import (
    MODELING_DIR,
    PROCESSED_DIR,
    calculate_metrics,
    create_baseline_predictions,
    create_leave_one_fruit_out_residuals,
    create_model,
    get_spectral_columns,
    prepare_features,
    tune_model,
    FINAL_TREES,
)


SCENARIOS = {
    "control_all_18_channels": {
        "excluded_channels": [],
        "excluded_fruits": [],
    },
    "exclude_channel_D": {
        "excluded_channels": ["D"],
        "excluded_fruits": [],
    },
    "exclude_Guava_0160": {
        "excluded_channels": [],
        "excluded_fruits": ["Guava_0160"],
    },
}


# Loads the raw-intensity dataset and its existing shared outer-fold assignments.
def load_raw_dataset():
    data_path = PROCESSED_DIR / "modeling_raw_intensity.csv"
    assignment_path = MODELING_DIR / "outer_fold_assignments.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset: {data_path}")

    if not assignment_path.exists():
        raise FileNotFoundError(f"Missing fold assignments: {assignment_path}")

    frame = pd.read_csv(data_path)
    assignments = pd.read_csv(assignment_path)

    assignments = assignments[
        assignments["dataset"] == "raw_intensity"
    ][["source_filename", "fold"]]

    if assignments["source_filename"].duplicated().any():
        raise ValueError("Duplicate raw-intensity fold assignments found.")

    frame["source_filename"] = frame["source_filename"].astype(str)
    assignments["source_filename"] = assignments["source_filename"].astype(str)

    frame = frame.merge(
        assignments,
        on="source_filename",
        how="left",
        validate="one_to_one",
    )

    if frame["fold"].isna().any():
        raise ValueError("Some raw-intensity samples have no outer-fold assignment.")

    frame["fold"] = frame["fold"].astype(int)

    if "Guava_0160" not in set(frame["fruit_group_id"]):
        raise ValueError("Expected quality-flagged fruit Guava_0160 was not found.")

    return frame


# Evaluates one sensitivity scenario using the existing grouped validation procedure.
def run_scenario(frame, scenario_name, excluded_channels, excluded_fruits):
    scenario_frame = frame[
        ~frame["fruit_group_id"].isin(excluded_fruits)
    ].copy()

    spectral_columns = get_spectral_columns("raw_intensity")
    spectral_columns = [
        column for column in spectral_columns
        if column.removeprefix("mean_") not in excluded_channels
    ]

    if not spectral_columns:
        raise ValueError(f"{scenario_name}: no spectral features remain.")

    prediction_records = []
    parameter_records = []

    print(f"\n{'=' * 72}")
    print(f"SCENARIO: {scenario_name}")
    print(f"Excluded channels: {excluded_channels or 'None'}")
    print(f"Excluded fruits: {excluded_fruits or 'None'}")
    print(
        f"Samples: {len(scenario_frame)} | "
        f"Physical fruits: {scenario_frame['fruit_group_id'].nunique()} | "
        f"Spectral features: {len(spectral_columns)}"
    )

    for fold in sorted(frame["fold"].unique()):
        train = scenario_frame[
            scenario_frame["fold"] != fold
        ].reset_index(drop=True)

        validation = scenario_frame[
            scenario_frame["fold"] == fold
        ].reset_index(drop=True)

        if train.empty or validation.empty:
            raise ValueError(
                f"{scenario_name}: fold {fold} has an empty train or validation set."
            )

        train_groups = set(train["fruit_group_id"])
        validation_groups = set(validation["fruit_group_id"])

        if train_groups.intersection(validation_groups):
            raise ValueError(
                f"{scenario_name}: physical-fruit leakage in outer fold {fold}."
            )

        baseline_predictions = create_baseline_predictions(train, validation)

        for index, (_, row) in enumerate(validation.iterrows()):
            prediction_records.append({
                "scenario": scenario_name,
                "fold": fold,
                "model": "variety_mean",
                "source_filename": row["source_filename"],
                "fruit_group_id": row["fruit_group_id"],
                "fruit_type": row["fruit_type"],
                "harmonised_variety": row["harmonised_variety"],
                "brix_actual": row["brix_value"],
                "brix_predicted": baseline_predictions["variety_mean"][index],
            })

        best_parameters, inner_score, _ = tune_model(
            train,
            "raw_intensity",
            spectral_columns,
        )

        residual_targets = create_leave_one_fruit_out_residuals(train)

        final_model = create_model(
            best_parameters,
            spectral_columns,
            FINAL_TREES,
        )

        X_train = prepare_features(train, spectral_columns)
        X_validation = prepare_features(validation, spectral_columns)

        final_model.fit(X_train, residual_targets)

        predictions = (
            baseline_predictions["variety_mean"]
            + final_model.predict(X_validation)
        )

        for index, (_, row) in enumerate(validation.iterrows()):
            prediction_records.append({
                "scenario": scenario_name,
                "fold": fold,
                "model": "variety_aware_extra_trees",
                "source_filename": row["source_filename"],
                "fruit_group_id": row["fruit_group_id"],
                "fruit_type": row["fruit_type"],
                "harmonised_variety": row["harmonised_variety"],
                "brix_actual": row["brix_value"],
                "brix_predicted": predictions[index],
            })

        parameter_records.append({
            "scenario": scenario_name,
            "fold": fold,
            "training_samples": len(train),
            "validation_samples": len(validation),
            "training_fruits": train["fruit_group_id"].nunique(),
            "validation_fruits": validation["fruit_group_id"].nunique(),
            "spectral_features": len(spectral_columns),
            "excluded_channels": ",".join(excluded_channels),
            "excluded_fruits": ",".join(excluded_fruits),
            **best_parameters,
            "inner_cv_rmse": inner_score,
        })

        print(
            f"Fold {fold}: train={len(train)}, validation={len(validation)}, "
            f"parameters={best_parameters}, inner RMSE={inner_score:.4f}"
        )

    predictions = pd.DataFrame(prediction_records)
    predictions = predictions.rename(columns={"scenario": "dataset"})
    metrics = calculate_metrics(predictions)

    return predictions, pd.DataFrame(parameter_records), metrics


# Runs all predefined sensitivity scenarios and saves their separate outputs.
def main():
    frame = load_raw_dataset()
    all_predictions = []
    all_parameters = []
    all_metrics = []

    for scenario_name, settings in SCENARIOS.items():
        predictions, parameters, metrics = run_scenario(
            frame,
            scenario_name,
            settings["excluded_channels"],
            settings["excluded_fruits"],
        )

        all_predictions.append(predictions)
        all_parameters.append(parameters)
        all_metrics.append(metrics)

    predictions = pd.concat(all_predictions, ignore_index=True)
    parameters = pd.concat(all_parameters, ignore_index=True)
    metrics = pd.concat(all_metrics, ignore_index=True)

    MODELING_DIR.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        MODELING_DIR / "data_quality_sensitivity_predictions.csv",
        index=False,
    )
    parameters.to_csv(
        MODELING_DIR / "data_quality_sensitivity_parameters.csv",
        index=False,
    )
    metrics.to_csv(
        MODELING_DIR / "data_quality_sensitivity_metrics.csv",
        index=False,
    )

    fruit_metrics = metrics[
        metrics["evaluation_level"] == "physical_fruit"
    ]

    overall = fruit_metrics[
        fruit_metrics["scope"] == "overall"
    ].sort_values(["dataset", "model"])

    variety_metrics = fruit_metrics[
        fruit_metrics["scope"].str.startswith("variety:")
    ].sort_values(["dataset", "scope", "model"])

    print("\nOVERALL PHYSICAL-FRUIT RESULTS")
    print(overall.to_string(index=False))

    print("\nVARIETY-LEVEL PHYSICAL-FRUIT RESULTS")
    print(variety_metrics.to_string(index=False))

    print("\nSaved:")
    print("outputs/modeling/data_quality_sensitivity_predictions.csv")
    print("outputs/modeling/data_quality_sensitivity_parameters.csv")
    print("outputs/modeling/data_quality_sensitivity_metrics.csv")


if __name__ == "__main__":
    main()
