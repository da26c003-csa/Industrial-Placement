
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELING_DIR = PROJECT_ROOT / "outputs" / "modeling"

DATASETS = {
    "raw_intensity": "modeling_raw_intensity.csv",
    "white_referenced": "modeling_white_referenced.csv",
    "recent_reference": "modeling_recent_reference.csv",
}

CHANNELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "R",
    "I", "S", "J", "T", "U", "V", "W", "K", "L"
]

CATEGORICAL_COLUMNS = ["fruit_type", "harmonised_variety"]

INNER_SPLITS = 4
TUNING_TREES = 200
FINAL_TREES = 400
RANDOM_STATE = 42

MAX_FEATURES_OPTIONS = [1.0, 0.7, "sqrt"]
MAX_DEPTH_OPTIONS = [None, 15]
MIN_SAMPLES_LEAF_OPTIONS = [1, 2, 4]


# Loads the modelling datasets and their shared outer-fold assignments.
def load_experiment_data():
    assignment_path = MODELING_DIR / "outer_fold_assignments.csv"

    if not assignment_path.exists():
        raise FileNotFoundError(f"Missing fold assignments: {assignment_path}")

    assignments = pd.read_csv(assignment_path)
    datasets = {}

    for dataset_name, filename in DATASETS.items():
        file_path = PROCESSED_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(f"Missing dataset: {file_path}")

        frame = pd.read_csv(file_path)

        required_columns = {
            "source_filename",
            "fruit_group_id",
            "fruit_type",
            "harmonised_variety",
            "brix_value",
        }

        missing = required_columns - set(frame.columns)

        if missing:
            raise ValueError(
                f"{dataset_name} is missing columns: {sorted(missing)}"
            )

        frame["source_filename"] = frame["source_filename"].astype(str)

        if frame["source_filename"].duplicated().any():
            raise ValueError(
                f"{dataset_name} contains duplicate source filenames."
            )

        dataset_assignments = assignments[
            assignments["dataset"] == dataset_name
        ][["source_filename", "fold"]]

        if dataset_assignments["source_filename"].duplicated().any():
            raise ValueError(
                f"{dataset_name} has duplicate fold assignments."
            )

        frame = frame.merge(
            dataset_assignments,
            on="source_filename",
            how="left",
            validate="one_to_one"
        )

        if frame["fold"].isna().any():
            raise ValueError(
                f"{dataset_name} contains samples without fold assignments."
            )

        if frame["fruit_group_id"].isna().any():
            raise ValueError(
                f"{dataset_name} contains missing physical-fruit IDs."
            )

        frame["fold"] = frame["fold"].astype(int)
        frame["brix_value"] = pd.to_numeric(
            frame["brix_value"],
            errors="raise"
        )

        frame = frame.reset_index(drop=True)
        datasets[dataset_name] = frame

    return datasets


# Returns the spectral feature columns for the selected dataset.
def get_spectral_columns(dataset_name):
    prefix = "mean" if dataset_name == "raw_intensity" else "od"
    return [f"{prefix}_{channel}" for channel in CHANNELS]


# Prepares categorical and spectral features for the model.
def prepare_features(frame, spectral_columns):
    features = frame[
        CATEGORICAL_COLUMNS + spectral_columns
    ].copy()

    for column in CATEGORICAL_COLUMNS:
        features[column] = features[column].fillna("Unknown").astype(str)

    for column in spectral_columns:
        features[column] = pd.to_numeric(
            features[column],
            errors="raise"
        )

    if features[spectral_columns].isna().any().any():
        raise ValueError("Missing spectral values found in model features.")

    if not np.isfinite(features[spectral_columns].to_numpy()).all():
        raise ValueError("Non-finite spectral values found in model features.")

    return features


# Calculates baseline predictions using only the supplied training data.
def create_baseline_predictions(train, validation):
    overall_mean = train["brix_value"].mean()

    fruit_type_means = train.groupby("fruit_type")[
        "brix_value"
    ].mean().to_dict()

    variety_means = train.groupby("harmonised_variety")[
        "brix_value"
    ].mean().to_dict()

    fruit_type_predictions = []
    variety_predictions = []

    for _, row in validation.iterrows():
        fruit_type = row["fruit_type"]
        variety = row["harmonised_variety"]

        fruit_type_prediction = fruit_type_means.get(
            fruit_type,
            overall_mean
        )

        if pd.notna(variety) and variety in variety_means:
            variety_prediction = variety_means[variety]
        else:
            variety_prediction = fruit_type_prediction

        fruit_type_predictions.append(fruit_type_prediction)
        variety_predictions.append(variety_prediction)

    return {
        "training_mean": np.full(len(validation), overall_mean),
        "fruit_type_mean": np.asarray(fruit_type_predictions),
        "variety_mean": np.asarray(variety_predictions)
    }


# Calculates training residuals using a baseline that excludes each fruit.
def create_leave_one_fruit_out_residuals(train):
    residuals = []

    for _, row in train.iterrows():
        reference = train[
            train["fruit_group_id"] != row["fruit_group_id"]
        ]

        if reference.empty:
            raise ValueError(
                "Cannot calculate leave-one-fruit-out baseline."
            )

        variety = row["harmonised_variety"]
        fruit_type = row["fruit_type"]

        if pd.notna(variety):
            variety_reference = reference[
                reference["harmonised_variety"] == variety
            ]
        else:
            variety_reference = pd.DataFrame()

        if not variety_reference.empty:
            baseline = variety_reference["brix_value"].mean()
        else:
            type_reference = reference[
                reference["fruit_type"] == fruit_type
            ]

            if not type_reference.empty:
                baseline = type_reference["brix_value"].mean()
            else:
                baseline = reference["brix_value"].mean()

        residuals.append(row["brix_value"] - baseline)

    return np.asarray(residuals)


# Builds a categorical and spectral Extra Trees regression pipeline.
def create_model(parameters, spectral_columns, n_estimators):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS
            ),
            (
                "spectra",
                "passthrough",
                spectral_columns
            )
        ]
    )

    regressor = ExtraTreesRegressor(
        n_estimators=n_estimators,
        max_features=parameters["max_features"],
        max_depth=parameters["max_depth"],
        min_samples_leaf=parameters["min_samples_leaf"],
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", regressor)
    ])


# Calculates RMSE after averaging predictions for each physical fruit.
def calculate_fruit_rmse(actual, predicted, groups):
    frame = pd.DataFrame({
        "fruit_group_id": np.asarray(groups),
        "actual": np.asarray(actual).reshape(-1),
        "predicted": np.asarray(predicted).reshape(-1)
    })

    aggregated = frame.groupby("fruit_group_id").agg(
        actual=("actual", "mean"),
        predicted=("predicted", "mean")
    )

    return float(np.sqrt(
        mean_squared_error(
            aggregated["actual"],
            aggregated["predicted"]
        )
    ))


# Tunes the residual model with grouped inner cross-validation.
def tune_model(train, dataset_name, spectral_columns):
    splitter = GroupKFold(n_splits=INNER_SPLITS)
    candidate_results = []

    parameter_combinations = product(
        MAX_FEATURES_OPTIONS,
        MAX_DEPTH_OPTIONS,
        MIN_SAMPLES_LEAF_OPTIONS
    )

    for max_features, max_depth, min_samples_leaf in parameter_combinations:
        parameters = {
            "max_features": max_features,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf
        }

        actual_values = []
        predicted_values = []
        validation_groups = []

        for train_indices, validation_indices in splitter.split(
            train,
            train["brix_value"],
            train["fruit_group_id"]
        ):
            inner_train = train.iloc[train_indices].reset_index(drop=True)
            inner_validation = train.iloc[
                validation_indices
            ].reset_index(drop=True)

            train_groups = set(inner_train["fruit_group_id"])
            validation_group_set = set(
                inner_validation["fruit_group_id"]
            )

            if train_groups.intersection(validation_group_set):
                raise ValueError(
                    "Physical-fruit leakage detected in inner CV."
                )

            residual_targets = create_leave_one_fruit_out_residuals(
                inner_train
            )

            model = create_model(
                parameters,
                spectral_columns,
                TUNING_TREES
            )

            X_train = prepare_features(
                inner_train,
                spectral_columns
            )

            X_validation = prepare_features(
                inner_validation,
                spectral_columns
            )

            model.fit(X_train, residual_targets)

            baseline = create_baseline_predictions(
                inner_train,
                inner_validation
            )["variety_mean"]

            residual_predictions = model.predict(X_validation)
            predictions = baseline + residual_predictions

            actual_values.extend(
                inner_validation["brix_value"].to_numpy()
            )

            predicted_values.extend(predictions)

            validation_groups.extend(
                inner_validation["fruit_group_id"].to_numpy()
            )

        score = calculate_fruit_rmse(
            actual_values,
            predicted_values,
            validation_groups
        )

        candidate_results.append({
            **parameters,
            "inner_cv_rmse": score
        })

    best_result = min(
        candidate_results,
        key=lambda result: result["inner_cv_rmse"]
    )

    best_parameters = {
        "max_features": best_result["max_features"],
        "max_depth": best_result["max_depth"],
        "min_samples_leaf": best_result["min_samples_leaf"]
    }

    return (
        best_parameters,
        best_result["inner_cv_rmse"],
        pd.DataFrame(candidate_results)
    )


# Calculates subsample and physical-fruit evaluation metrics.
def calculate_metrics(predictions):
    results = []

    for dataset_name in predictions["dataset"].unique():
        dataset_frame = predictions[
            predictions["dataset"] == dataset_name
        ]

        for model_name in dataset_frame["model"].unique():
            model_frame = dataset_frame[
                dataset_frame["model"] == model_name
            ]

            fruit_frame = model_frame.groupby(
                "fruit_group_id",
                as_index=False
            ).agg(
                brix_actual=("brix_actual", "mean"),
                brix_predicted=("brix_predicted", "mean"),
                fruit_type=("fruit_type", "first"),
                harmonised_variety=("harmonised_variety", "first")
            )

            evaluation_frames = [
                ("subsample", model_frame),
                ("physical_fruit", fruit_frame)
            ]

            for evaluation_level, evaluation_frame in evaluation_frames:
                scopes = [("overall", evaluation_frame)]

                for fruit_type in sorted(
                    evaluation_frame["fruit_type"].dropna().unique()
                ):
                    scopes.append((
                        f"fruit_type:{fruit_type}",
                        evaluation_frame[
                            evaluation_frame["fruit_type"] == fruit_type
                        ]
                    ))

                for variety in sorted(
                    evaluation_frame["harmonised_variety"].dropna().unique()
                ):
                    scopes.append((
                        f"variety:{variety}",
                        evaluation_frame[
                            evaluation_frame["harmonised_variety"] == variety
                        ]
                    ))

                for scope, scoped_frame in scopes:
                    if len(scoped_frame) == 0:
                        continue

                    actual = scoped_frame["brix_actual"]
                    predicted = scoped_frame["brix_predicted"]

                    results.append({
                        "dataset": dataset_name,
                        "model": model_name,
                        "evaluation_level": evaluation_level,
                        "scope": scope,
                        "samples": len(scoped_frame),
                        "rmse": np.sqrt(
                            mean_squared_error(actual, predicted)
                        ),
                        "mae": mean_absolute_error(actual, predicted),
                        "r2": (
                            r2_score(actual, predicted)
                            if len(scoped_frame) >= 2
                            else np.nan
                        )
                    })

    return pd.DataFrame(results)


# Runs the variety-aware model and baselines across the shared outer folds.
def run_experiments(datasets):
    prediction_records = []
    parameter_records = []
    importance_records = []

    for dataset_name, frame in datasets.items():
        print(f"\nProcessing {dataset_name}")

        spectral_columns = get_spectral_columns(dataset_name)
        missing_features = set(spectral_columns) - set(frame.columns)

        if missing_features:
            raise ValueError(
                f"{dataset_name} is missing features: {sorted(missing_features)}"
            )

        for fold in sorted(frame["fold"].unique()):
            train = frame[frame["fold"] != fold].reset_index(drop=True)
            validation = frame[frame["fold"] == fold].reset_index(drop=True)

            train_groups = set(train["fruit_group_id"])
            validation_groups = set(validation["fruit_group_id"])

            if train_groups.intersection(validation_groups):
                raise ValueError(
                    f"Physical-fruit leakage detected in outer fold {fold}."
                )

            baseline_predictions = create_baseline_predictions(
                train,
                validation
            )

            for model_name, values in baseline_predictions.items():
                for index, (_, row) in enumerate(validation.iterrows()):
                    prediction_records.append({
                        "dataset": dataset_name,
                        "fold": fold,
                        "model": model_name,
                        "source_filename": row["source_filename"],
                        "fruit_group_id": row["fruit_group_id"],
                        "fruit_type": row["fruit_type"],
                        "harmonised_variety": row["harmonised_variety"],
                        "brix_actual": row["brix_value"],
                        "brix_predicted": values[index]
                    })

            best_parameters, inner_score, _ = tune_model(
                train,
                dataset_name,
                spectral_columns
            )

            residual_targets = create_leave_one_fruit_out_residuals(
                train
            )

            final_model = create_model(
                best_parameters,
                spectral_columns,
                FINAL_TREES
            )

            X_train = prepare_features(train, spectral_columns)
            X_validation = prepare_features(
                validation,
                spectral_columns
            )

            final_model.fit(X_train, residual_targets)

            baseline = baseline_predictions["variety_mean"]
            residual_predictions = final_model.predict(X_validation)
            predictions = baseline + residual_predictions

            for index, (_, row) in enumerate(validation.iterrows()):
                prediction_records.append({
                    "dataset": dataset_name,
                    "fold": fold,
                    "model": "variety_aware_extra_trees",
                    "source_filename": row["source_filename"],
                    "fruit_group_id": row["fruit_group_id"],
                    "fruit_type": row["fruit_type"],
                    "harmonised_variety": row["harmonised_variety"],
                    "brix_actual": row["brix_value"],
                    "brix_predicted": predictions[index]
                })

            parameter_records.append({
                "dataset": dataset_name,
                "fold": fold,
                **best_parameters,
                "inner_cv_rmse": inner_score
            })

            preprocessor = final_model.named_steps["preprocessor"]
            feature_names = preprocessor.get_feature_names_out()
            feature_values = final_model.named_steps[
                "model"
            ].feature_importances_

            for feature, importance in zip(
                feature_names,
                feature_values
            ):
                importance_records.append({
                    "dataset": dataset_name,
                    "fold": fold,
                    "feature": feature,
                    "importance": importance
                })

            print(
                f"Fold {fold}: training samples={len(train)}, "
                f"validation samples={len(validation)}, "
                f"selected parameters={best_parameters}, "
                f"inner CV RMSE={inner_score:.4f}"
            )

    return (
        pd.DataFrame(prediction_records),
        pd.DataFrame(parameter_records),
        pd.DataFrame(importance_records)
    )


# Saves predictions, selected parameters, feature importance and metrics.
def save_results(predictions, parameters, importance, metrics):
    MODELING_DIR.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        MODELING_DIR / "variety_aware_extra_trees_predictions.csv",
        index=False
    )

    parameters.to_csv(
        MODELING_DIR / "variety_aware_extra_trees_parameters.csv",
        index=False
    )

    importance.to_csv(
        MODELING_DIR / "variety_aware_extra_trees_feature_importance.csv",
        index=False
    )

    metrics.to_csv(
        MODELING_DIR / "variety_aware_extra_trees_metrics.csv",
        index=False
    )


# Executes the variety-aware Extra Trees experiment.
def main():
    datasets = load_experiment_data()

    predictions, parameters, importance = run_experiments(datasets)

    metrics = calculate_metrics(predictions)

    save_results(
        predictions,
        parameters,
        importance,
        metrics
    )

    fruit_metrics = metrics[
        metrics["evaluation_level"] == "physical_fruit"
    ]

    print("\nPHYSICAL-FRUIT-LEVEL RESULTS")
    print("--------------------------------")
    print(
        fruit_metrics[
            fruit_metrics["scope"] == "overall"
        ].sort_values(
            ["dataset", "model"]
        ).to_string(index=False)
    )

    print("\nVARIETY-LEVEL RESULTS")
    print("--------------------------------")
    print(
        fruit_metrics[
            fruit_metrics["scope"].str.startswith("variety:")
        ].sort_values(
            ["dataset", "scope", "model"]
        ).to_string(index=False)
    )

    print("\nSELECTED PARAMETERS")
    print("--------------------------------")
    print(parameters.to_string(index=False))

    print("\nSaved results:")
    print("outputs/modeling/variety_aware_extra_trees_predictions.csv")
    print("outputs/modeling/variety_aware_extra_trees_parameters.csv")
    print("outputs/modeling/variety_aware_extra_trees_feature_importance.csv")
    print("outputs/modeling/variety_aware_extra_trees_metrics.csv")


if __name__ == "__main__":
    main()
