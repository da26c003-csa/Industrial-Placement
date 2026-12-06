
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold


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

        datasets[dataset_name] = frame

    return datasets


# Returns the ordered spectral feature columns for a modelling dataset.
def get_feature_columns(dataset_name):
    prefix = "mean" if dataset_name == "raw_intensity" else "od"
    return [f"{prefix}_{channel}" for channel in CHANNELS]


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


# Creates a candidate Extra Trees model with the selected hyperparameters.
def create_extra_trees_model(parameters, n_estimators):
    return ExtraTreesRegressor(
        n_estimators=n_estimators,
        max_features=parameters["max_features"],
        max_depth=parameters["max_depth"],
        min_samples_leaf=parameters["min_samples_leaf"],
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# Selects Extra Trees hyperparameters using grouped inner cross-validation.
def tune_extra_trees(X, y, groups):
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
            X,
            y,
            groups
        ):
            X_train = X.iloc[train_indices]
            X_validation = X.iloc[validation_indices]

            y_train = y.iloc[train_indices]
            y_validation = y.iloc[validation_indices]

            group_train = groups.iloc[train_indices]
            group_validation = groups.iloc[validation_indices]

            if set(group_train).intersection(set(group_validation)):
                raise ValueError("Physical-fruit leakage detected in inner CV.")

            model = create_extra_trees_model(
                parameters,
                TUNING_TREES
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_validation)

            actual_values.extend(y_validation.to_numpy())
            predicted_values.extend(predictions)
            validation_groups.extend(group_validation.to_numpy())

        score = calculate_fruit_rmse(
            actual_values,
            predicted_values,
            validation_groups
        )

        candidate_results.append({
            **parameters,
            "inner_cv_rmse": score
        })

    results = pd.DataFrame(candidate_results)

    best_result = min(
        candidate_results,
        key=lambda result: result["inner_cv_rmse"]
    )

    best_parameters = {
        "max_features": best_result["max_features"],
        "max_depth": best_result["max_depth"],
        "min_samples_leaf": best_result["min_samples_leaf"]
    }

    return best_parameters, best_result["inner_cv_rmse"], results

# Generates training-fold mean predictions for the three baseline models.
def create_baseline_predictions(train, validation):
    overall_mean = train["brix_value"].mean()

    fruit_type_means = train.groupby("fruit_type")[
        "brix_value"
    ].mean().to_dict()

    variety_means = train.groupby("harmonised_variety")[
        "brix_value"
    ].mean().to_dict()

    predictions = {
        "training_mean": np.full(len(validation), overall_mean),
        "fruit_type_mean": validation["fruit_type"].map(
            fruit_type_means
        ).fillna(overall_mean).to_numpy()
    }

    variety_predictions = []

    for _, row in validation.iterrows():
        variety = row["harmonised_variety"]
        fruit_type = row["fruit_type"]

        if pd.notna(variety) and variety in variety_means:
            prediction = variety_means[variety]
        elif fruit_type in fruit_type_means:
            prediction = fruit_type_means[fruit_type]
        else:
            prediction = overall_mean

        variety_predictions.append(prediction)

    predictions["variety_mean"] = np.asarray(variety_predictions)

    return predictions


# Calculates subsample-level and physical-fruit-level evaluation metrics.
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


# Runs Extra Trees and the baselines using the shared outer folds.
def run_experiments(datasets):
    prediction_records = []
    parameter_records = []
    importance_records = []

    for dataset_name, frame in datasets.items():
        print(f"\nProcessing {dataset_name}")

        feature_columns = get_feature_columns(dataset_name)
        missing_features = set(feature_columns) - set(frame.columns)

        if missing_features:
            raise ValueError(
                f"{dataset_name} is missing features: {sorted(missing_features)}"
            )

        X_all = frame[feature_columns].apply(
            pd.to_numeric,
            errors="raise"
        )

        if X_all.isna().any().any():
            raise ValueError(
                f"{dataset_name} contains missing spectral feature values."
            )

        if not np.isfinite(X_all.to_numpy()).all():
            raise ValueError(
                f"{dataset_name} contains non-finite spectral features."
            )

        for fold in sorted(frame["fold"].unique()):
            train_indices = frame.index[frame["fold"] != fold]
            validation_indices = frame.index[frame["fold"] == fold]

            train = frame.loc[train_indices].copy()
            validation = frame.loc[validation_indices].copy()

            train_groups = set(train["fruit_group_id"])
            validation_groups = set(validation["fruit_group_id"])

            if train_groups.intersection(validation_groups):
                raise ValueError(
                    f"Physical-fruit leakage detected in outer fold {fold}."
                )

            X_train = X_all.loc[train_indices].reset_index(drop=True)
            X_validation = X_all.loc[validation_indices]

            y_train = train["brix_value"].reset_index(drop=True)
            y_validation = validation["brix_value"]

            groups_train = train["fruit_group_id"].reset_index(drop=True)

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

            best_parameters, inner_score, _ = tune_extra_trees(
                X_train,
                y_train,
                groups_train
            )

            final_model = create_extra_trees_model(
                best_parameters,
                FINAL_TREES
            )

            final_model.fit(X_train, y_train)

            predictions = final_model.predict(X_validation)

            for index, (_, row) in enumerate(validation.iterrows()):
                prediction_records.append({
                    "dataset": dataset_name,
                    "fold": fold,
                    "model": "extra_trees",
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

            for feature, importance in zip(
                feature_columns,
                final_model.feature_importances_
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


# Saves predictions, parameters, feature importance and evaluation metrics.
def save_results(predictions, parameters, importance, metrics):
    MODELING_DIR.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        MODELING_DIR / "shared_extra_trees_predictions.csv",
        index=False
    )

    parameters.to_csv(
        MODELING_DIR / "shared_extra_trees_selected_parameters.csv",
        index=False
    )

    importance.to_csv(
        MODELING_DIR / "shared_extra_trees_feature_importance.csv",
        index=False
    )

    metrics.to_csv(
        MODELING_DIR / "shared_extra_trees_metrics.csv",
        index=False
    )


# Executes the shared-fold Extra Trees experiment.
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
    print("outputs/modeling/shared_extra_trees_predictions.csv")
    print("outputs/modeling/shared_extra_trees_selected_parameters.csv")
    print("outputs/modeling/shared_extra_trees_feature_importance.csv")
    print("outputs/modeling/shared_extra_trees_metrics.csv")


if __name__ == "__main__":
    main()
