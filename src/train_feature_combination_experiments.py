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

CHANNELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "R",
    "I", "S", "J", "T", "U", "V", "W", "K", "L"
]

CATEGORICAL_COLUMNS = ["fruit_type", "harmonised_variety"]

FEATURE_SETS = {
    "raw_intensity": [f"mean_{channel}" for channel in CHANNELS],
    "white_referenced": [f"od_{channel}" for channel in CHANNELS],
    "combined": (
        [f"mean_{channel}" for channel in CHANNELS]
        + [f"od_{channel}" for channel in CHANNELS]
    ),
}

INNER_SPLITS = 4
TUNING_TREES = 200
FINAL_TREES = 400
RANDOM_STATE = 42

MAX_FEATURES_OPTIONS = [1.0, 0.7, "sqrt"]
MAX_DEPTH_OPTIONS = [None, 15]
MIN_SAMPLES_LEAF_OPTIONS = [1, 2, 4]


# Loads, matches and validates the raw and white-referenced modelling samples.
def load_experiment_data():
    raw_path = PROCESSED_DIR / "modeling_raw_intensity.csv"
    white_path = PROCESSED_DIR / "modeling_white_referenced.csv"
    assignment_path = MODELING_DIR / "outer_fold_assignments.csv"

    for path in [raw_path, white_path, assignment_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    raw = pd.read_csv(raw_path)
    white = pd.read_csv(white_path)
    assignments = pd.read_csv(assignment_path)

    required_metadata = {
        "source_filename",
        "fruit_group_id",
        "fruit_type",
        "harmonised_variety",
        "brix_value",
    }

    for dataset_name, frame in [
        ("raw_intensity", raw),
        ("white_referenced", white),
    ]:
        missing = required_metadata - set(frame.columns)
        if missing:
            raise ValueError(
                f"{dataset_name} is missing required columns: {sorted(missing)}"
            )

        frame["source_filename"] = frame["source_filename"].astype(str)

        if frame["source_filename"].duplicated().any():
            raise ValueError(
                f"{dataset_name} contains duplicate source filenames."
            )

    if assignments["source_filename"].isna().any():
        raise ValueError("Fold assignments contain missing source filenames.")

    matched = raw.merge(
        white[["source_filename"] + FEATURE_SETS["white_referenced"] + [
            "fruit_group_id", "fruit_type", "harmonised_variety", "brix_value"
        ]],
        on="source_filename",
        how="inner",
        suffixes=("_raw", "_od"),
        validate="one_to_one",
    )

    if len(matched) != len(white):
        raise ValueError(
            "Not every white-referenced sample has a matching raw-intensity sample."
        )

    if len(matched) != 440:
        print(
            f"WARNING: Expected 440 matched samples based on the inspected data; "
            f"found {len(matched)}. Continuing after metadata checks."
        )

    for column in ["fruit_group_id", "fruit_type", "harmonised_variety"]:
        raw_values = matched[f"{column}_raw"].fillna("<MISSING>").astype(str)
        od_values = matched[f"{column}_od"].fillna("<MISSING>").astype(str)
        if not raw_values.equals(od_values):
            raise ValueError(
                f"Raw and white-referenced samples disagree on {column}."
            )

    raw_brix = pd.to_numeric(matched["brix_value_raw"], errors="raise")
    od_brix = pd.to_numeric(matched["brix_value_od"], errors="raise")
    if not np.allclose(raw_brix, od_brix, rtol=0, atol=1e-10):
        raise ValueError("Raw and white-referenced samples have different Brix targets.")

    if assignments.duplicated(["dataset", "source_filename"]).any():
        raise ValueError("Duplicate dataset/source-filename fold assignments found.")

    raw_assignments = assignments[
        assignments["dataset"] == "raw_intensity"
    ][["source_filename", "fruit_group_id", "fold"]].rename(
        columns={"fruit_group_id": "assignment_group_raw", "fold": "fold_raw"}
    )
    white_assignments = assignments[
        assignments["dataset"] == "white_referenced"
    ][["source_filename", "fruit_group_id", "fold"]].rename(
        columns={"fruit_group_id": "assignment_group_od", "fold": "fold_od"}
    )

    matched = matched.merge(
        raw_assignments,
        on="source_filename",
        how="left",
        validate="one_to_one",
    ).merge(
        white_assignments,
        on="source_filename",
        how="left",
        validate="one_to_one",
    )

    if matched[["fold_raw", "fold_od"]].isna().any().any():
        raise ValueError("One or more matched samples are missing fold assignments.")

    if not (matched["fold_raw"].astype(int) == matched["fold_od"].astype(int)).all():
        raise ValueError("Raw and white-referenced samples have inconsistent folds.")

    if not (
        matched["assignment_group_raw"].astype(str)
        == matched["assignment_group_od"].astype(str)
    ).all():
        raise ValueError("Fold assignments disagree on physical-fruit IDs.")

    if not (
        matched["assignment_group_raw"].astype(str)
        == matched["fruit_group_id_raw"].astype(str)
    ).all():
        raise ValueError("Raw fold assignments disagree with raw dataset fruit IDs.")

    if not (
        matched["assignment_group_od"].astype(str)
        == matched["fruit_group_id_od"].astype(str)
    ).all():
        raise ValueError("White fold assignments disagree with white dataset fruit IDs.")

    matched["fruit_group_id"] = matched["fruit_group_id_raw"]
    matched["fruit_type"] = matched["fruit_type_raw"]
    matched["harmonised_variety"] = matched["harmonised_variety_raw"]
    matched["brix_value"] = pd.to_numeric(matched["brix_value_raw"], errors="raise")
    matched["fold"] = matched["fold_raw"].astype(int)
    matched = matched.reset_index(drop=True)

    fruit_fold_counts = matched.groupby("fruit_group_id")["fold"].nunique()
    if (fruit_fold_counts > 1).any():
        raise ValueError("A physical fruit appears in more than one outer fold.")

    if set(matched["fold"].unique()) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected exactly five outer folds numbered 1 through 5.")

    print(f"Matched samples: {len(matched)}")
    print(f"Physical fruits: {matched['fruit_group_id'].nunique()}")
    print("Fold distribution:")
    print(matched.groupby("fold").size().to_string())

    return matched


# Prepares categorical and spectral features for one feature set.
def prepare_features(frame, spectral_columns):
    features = frame[CATEGORICAL_COLUMNS + spectral_columns].copy()

    for column in CATEGORICAL_COLUMNS:
        features[column] = features[column].fillna("Unknown").astype(str)

    for column in spectral_columns:
        features[column] = pd.to_numeric(features[column], errors="raise")

    if features[spectral_columns].isna().any().any():
        raise ValueError("Missing spectral values found in model features.")

    if not np.isfinite(features[spectral_columns].to_numpy()).all():
        raise ValueError("Non-finite spectral values found in model features.")

    return features


# Calculates baseline predictions using only the supplied training data.
def create_baseline_predictions(train, validation):
    overall_mean = train["brix_value"].mean()

    fruit_type_means = train.groupby("fruit_type")["brix_value"].mean().to_dict()
    variety_means = train.groupby("harmonised_variety")["brix_value"].mean().to_dict()

    fruit_type_predictions = []
    variety_predictions = []

    for _, row in validation.iterrows():
        fruit_type = row["fruit_type"]
        variety = row["harmonised_variety"]

        fruit_type_prediction = fruit_type_means.get(fruit_type, overall_mean)

        if pd.notna(variety) and variety in variety_means:
            variety_prediction = variety_means[variety]
        else:
            variety_prediction = fruit_type_prediction

        fruit_type_predictions.append(fruit_type_prediction)
        variety_predictions.append(variety_prediction)

    return {
        "training_mean": np.full(len(validation), overall_mean),
        "fruit_type_mean": np.asarray(fruit_type_predictions),
        "variety_mean": np.asarray(variety_predictions),
    }


# Calculates training residuals using a baseline that excludes each physical fruit.
def create_leave_one_fruit_out_residuals(train):
    residuals = []

    for _, row in train.iterrows():
        reference = train[
            train["fruit_group_id"] != row["fruit_group_id"]
        ]

        if reference.empty:
            raise ValueError("Cannot calculate leave-one-fruit-out baseline.")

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
            type_reference = reference[reference["fruit_type"] == fruit_type]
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
                CATEGORICAL_COLUMNS,
            ),
            ("spectra", "passthrough", spectral_columns),
        ]
    )

    regressor = ExtraTreesRegressor(
        n_estimators=n_estimators,
        max_features=parameters["max_features"],
        max_depth=parameters["max_depth"],
        min_samples_leaf=parameters["min_samples_leaf"],
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", regressor),
    ])


# Calculates RMSE after averaging predictions for each physical fruit.
def calculate_fruit_rmse(actual, predicted, groups):
    frame = pd.DataFrame({
        "fruit_group_id": np.asarray(groups),
        "actual": np.asarray(actual).reshape(-1),
        "predicted": np.asarray(predicted).reshape(-1),
    })

    aggregated = frame.groupby("fruit_group_id").agg(
        actual=("actual", "mean"),
        predicted=("predicted", "mean"),
    )

    return float(np.sqrt(mean_squared_error(
        aggregated["actual"],
        aggregated["predicted"],
    )))


# Tunes the residual model with grouped inner cross-validation.
def tune_model(train, spectral_columns):
    splitter = GroupKFold(n_splits=INNER_SPLITS)
    candidate_results = []

    parameter_combinations = product(
        MAX_FEATURES_OPTIONS,
        MAX_DEPTH_OPTIONS,
        MIN_SAMPLES_LEAF_OPTIONS,
    )

    for max_features, max_depth, min_samples_leaf in parameter_combinations:
        parameters = {
            "max_features": max_features,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
        }

        actual_values = []
        predicted_values = []
        validation_groups = []

        for train_indices, validation_indices in splitter.split(
            train,
            train["brix_value"],
            train["fruit_group_id"],
        ):
            inner_train = train.iloc[train_indices].reset_index(drop=True)
            inner_validation = train.iloc[validation_indices].reset_index(drop=True)

            train_groups = set(inner_train["fruit_group_id"])
            validation_group_set = set(inner_validation["fruit_group_id"])
            if train_groups.intersection(validation_group_set):
                raise ValueError("Physical-fruit leakage detected in inner CV.")

            residual_targets = create_leave_one_fruit_out_residuals(inner_train)
            model = create_model(parameters, spectral_columns, TUNING_TREES)

            X_train = prepare_features(inner_train, spectral_columns)
            X_validation = prepare_features(inner_validation, spectral_columns)
            model.fit(X_train, residual_targets)

            baseline = create_baseline_predictions(
                inner_train,
                inner_validation,
            )["variety_mean"]
            residual_predictions = model.predict(X_validation)
            predictions = baseline + residual_predictions

            actual_values.extend(inner_validation["brix_value"].to_numpy())
            predicted_values.extend(predictions)
            validation_groups.extend(inner_validation["fruit_group_id"].to_numpy())

        score = calculate_fruit_rmse(
            actual_values,
            predicted_values,
            validation_groups,
        )

        candidate_results.append({
            **parameters,
            "inner_cv_rmse": score,
        })

    best_result = min(candidate_results, key=lambda result: result["inner_cv_rmse"])
    best_parameters = {
        "max_features": best_result["max_features"],
        "max_depth": best_result["max_depth"],
        "min_samples_leaf": best_result["min_samples_leaf"],
    }

    return best_parameters, best_result["inner_cv_rmse"], pd.DataFrame(candidate_results)


# Calculates subsample-level and physical-fruit-level evaluation metrics.
def calculate_metrics(predictions):
    results = []

    for feature_set in predictions["feature_set"].unique():
        feature_frame = predictions[predictions["feature_set"] == feature_set]

        for model_name in feature_frame["model"].unique():
            model_frame = feature_frame[feature_frame["model"] == model_name]
            fruit_frame = model_frame.groupby(
                "fruit_group_id",
                as_index=False,
            ).agg(
                brix_actual=("brix_actual", "mean"),
                brix_predicted=("brix_predicted", "mean"),
                fruit_type=("fruit_type", "first"),
                harmonised_variety=("harmonised_variety", "first"),
            )

            evaluation_frames = [
                ("subsample", model_frame),
                ("physical_fruit", fruit_frame),
            ]

            for evaluation_level, evaluation_frame in evaluation_frames:
                scopes = [("overall", evaluation_frame)]

                for fruit_type in sorted(evaluation_frame["fruit_type"].dropna().unique()):
                    scopes.append((
                        f"fruit_type:{fruit_type}",
                        evaluation_frame[evaluation_frame["fruit_type"] == fruit_type],
                    ))

                for variety in sorted(
                    evaluation_frame["harmonised_variety"].dropna().unique()
                ):
                    scopes.append((
                        f"variety:{variety}",
                        evaluation_frame[
                            evaluation_frame["harmonised_variety"] == variety
                        ],
                    ))

                for scope, scoped_frame in scopes:
                    if len(scoped_frame) == 0:
                        continue

                    actual = scoped_frame["brix_actual"]
                    predicted = scoped_frame["brix_predicted"]

                    results.append({
                        "feature_set": feature_set,
                        "model": model_name,
                        "evaluation_level": evaluation_level,
                        "scope": scope,
                        "samples": len(scoped_frame),
                        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
                        "mae": mean_absolute_error(actual, predicted),
                        "r2": r2_score(actual, predicted) if len(scoped_frame) >= 2 else np.nan,
                    })

    return pd.DataFrame(results)


# Runs all three feature sets across the same five outer folds.
def run_experiments(frame):
    prediction_records = []
    parameter_records = []
    tuning_records = []
    importance_records = []

    for feature_set, spectral_columns in FEATURE_SETS.items():
        print(f"\nProcessing feature set: {feature_set}")
        missing_features = set(spectral_columns) - set(frame.columns)
        if missing_features:
            raise ValueError(
                f"{feature_set} is missing features: {sorted(missing_features)}"
            )

        for fold in sorted(frame["fold"].unique()):
            train = frame[frame["fold"] != fold].reset_index(drop=True)
            validation = frame[frame["fold"] == fold].reset_index(drop=True)

            train_groups = set(train["fruit_group_id"])
            validation_group_set = set(validation["fruit_group_id"])
            if train_groups.intersection(validation_group_set):
                raise ValueError(
                    f"Physical-fruit leakage detected in outer fold {fold}."
                )

            baseline_predictions = create_baseline_predictions(train, validation)

            for model_name, values in baseline_predictions.items():
                for index, (_, row) in enumerate(validation.iterrows()):
                    prediction_records.append({
                        "feature_set": feature_set,
                        "fold": fold,
                        "model": model_name,
                        "source_filename": row["source_filename"],
                        "fruit_group_id": row["fruit_group_id"],
                        "fruit_type": row["fruit_type"],
                        "harmonised_variety": row["harmonised_variety"],
                        "brix_actual": row["brix_value"],
                        "brix_predicted": values[index],
                    })

            best_parameters, inner_score, candidate_results = tune_model(
                train,
                spectral_columns,
            )

            candidate_results.insert(0, "outer_fold", fold)
            candidate_results.insert(0, "feature_set", feature_set)
            tuning_records.extend(candidate_results.to_dict("records"))

            residual_targets = create_leave_one_fruit_out_residuals(train)
            final_model = create_model(best_parameters, spectral_columns, FINAL_TREES)

            X_train = prepare_features(train, spectral_columns)
            X_validation = prepare_features(validation, spectral_columns)
            final_model.fit(X_train, residual_targets)

            baseline = baseline_predictions["variety_mean"]
            residual_predictions = final_model.predict(X_validation)
            predictions = baseline + residual_predictions

            for index, (_, row) in enumerate(validation.iterrows()):
                prediction_records.append({
                    "feature_set": feature_set,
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
                "feature_set": feature_set,
                "fold": fold,
                **best_parameters,
                "inner_cv_rmse": inner_score,
            })

            preprocessor = final_model.named_steps["preprocessor"]
            feature_names = preprocessor.get_feature_names_out()
            feature_values = final_model.named_steps["model"].feature_importances_

            for feature, importance in zip(feature_names, feature_values):
                importance_records.append({
                    "feature_set": feature_set,
                    "fold": fold,
                    "feature": feature,
                    "importance": importance,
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
        pd.DataFrame(tuning_records),
        pd.DataFrame(importance_records),
    )


# Saves experiment predictions, selected parameters, tuning scores, importance and metrics.
def save_results(predictions, parameters, tuning, importance, metrics):
    MODELING_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "feature_combination_predictions.csv": predictions,
        "feature_combination_parameters.csv": parameters,
        "feature_combination_tuning_results.csv": tuning,
        "feature_combination_feature_importance.csv": importance,
        "feature_combination_metrics.csv": metrics,
    }

    for filename, frame in outputs.items():
        frame.to_csv(MODELING_DIR / filename, index=False)


# Executes the matched-sample feature-combination experiment.
def main():
    frame = load_experiment_data()
    predictions, parameters, tuning, importance = run_experiments(frame)
    metrics = calculate_metrics(predictions)
    save_results(predictions, parameters, tuning, importance, metrics)

    fruit_metrics = metrics[metrics["evaluation_level"] == "physical_fruit"]

    print("\nPHYSICAL-FRUIT-LEVEL OVERALL RESULTS")
    print("------------------------------------")
    print(
        fruit_metrics[fruit_metrics["scope"] == "overall"]
        .sort_values(["feature_set", "model"])
        .to_string(index=False)
    )

    print("\nPHYSICAL-FRUIT-LEVEL VARIETY RESULTS")
    print("------------------------------------")
    print(
        fruit_metrics[fruit_metrics["scope"].str.startswith("variety:")]
        .sort_values(["feature_set", "scope", "model"])
        .to_string(index=False)
    )

    print("\nSELECTED PARAMETERS")
    print("-------------------")
    print(parameters.to_string(index=False))

    print("\nSaved results:")
    for filename in [
        "feature_combination_predictions.csv",
        "feature_combination_parameters.csv",
        "feature_combination_tuning_results.csv",
        "feature_combination_feature_importance.csv",
        "feature_combination_metrics.csv",
    ]:
        print(f"outputs/modeling/{filename}")


if __name__ == "__main__":
    main()
