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
FEATURE_COUNTS = [18, 12, 9, 6, 3]
INNER_SPLITS = 4
TUNING_TREES = 200
FINAL_TREES = 400
SELECTION_TREES = 400
RANDOM_STATE = 42

MAX_FEATURES_OPTIONS = [1.0, 0.7, "sqrt"]
MAX_DEPTH_OPTIONS = [None, 15]
MIN_SAMPLES_LEAF_OPTIONS = [1, 2, 4]


# Loads the raw-intensity dataset and its shared outer-fold assignments.
def load_experiment_data():
    data_path = PROCESSED_DIR / "modeling_raw_intensity.csv"
    assignment_path = MODELING_DIR / "outer_fold_assignments.csv"

    for path in [data_path, assignment_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    frame = pd.read_csv(data_path)
    assignments = pd.read_csv(assignment_path)

    required_columns = {
        "source_filename",
        "fruit_group_id",
        "fruit_type",
        "harmonised_variety",
        "brix_value",
    }
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"Raw-intensity dataset is missing columns: {sorted(missing)}")

    required_assignment_columns = {
        "dataset", "source_filename", "fruit_group_id", "fold"
    }
    missing_assignments = required_assignment_columns - set(assignments.columns)
    if missing_assignments:
        raise ValueError(
            f"Fold assignments are missing columns: {sorted(missing_assignments)}"
        )

    frame["source_filename"] = frame["source_filename"].astype(str)
    if frame["source_filename"].duplicated().any():
        raise ValueError("Raw-intensity dataset contains duplicate source filenames.")

    assignments = assignments[
        assignments["dataset"] == "raw_intensity"
    ][["source_filename", "fruit_group_id", "fold"]].copy()
    assignments["source_filename"] = assignments["source_filename"].astype(str)

    if assignments["source_filename"].duplicated().any():
        raise ValueError("Raw-intensity fold assignments contain duplicate filenames.")

    frame = frame.merge(
        assignments,
        on="source_filename",
        how="left",
        suffixes=("", "_assignment"),
        validate="one_to_one",
    )

    if frame["fold"].isna().any():
        raise ValueError("One or more raw-intensity samples have no outer-fold assignment.")

    if frame["fruit_group_id_assignment"].isna().any():
        raise ValueError("Fold assignments contain missing physical-fruit IDs.")

    if not (
        frame["fruit_group_id"].astype(str)
        == frame["fruit_group_id_assignment"].astype(str)
    ).all():
        raise ValueError("Dataset and fold assignments disagree on physical-fruit IDs.")

    frame["fold"] = frame["fold"].astype(int)
    frame["brix_value"] = pd.to_numeric(frame["brix_value"], errors="raise")
    frame = frame.drop(columns=["fruit_group_id_assignment"]).reset_index(drop=True)

    spectral_columns = [f"mean_{channel}" for channel in CHANNELS]
    missing_features = set(spectral_columns) - set(frame.columns)
    if missing_features:
        raise ValueError(f"Raw-intensity dataset is missing features: {sorted(missing_features)}")

    if set(frame["fold"].unique()) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected exactly five outer folds numbered 1 through 5.")

    fruit_fold_counts = frame.groupby("fruit_group_id")["fold"].nunique()
    if (fruit_fold_counts > 1).any():
        raise ValueError("A physical fruit appears in more than one outer fold.")

    print(f"Raw-intensity samples: {len(frame)}")
    print(f"Physical fruits: {frame['fruit_group_id'].nunique()}")
    print("Outer-fold distribution:")
    print(frame.groupby("fold").size().to_string())

    return frame


# Prepares categorical and spectral features for the model.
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


# Ranks spectral channels using only the supplied training fruits.
def rank_spectral_channels(train):
    spectral_columns = [f"mean_{channel}" for channel in CHANNELS]
    residual_targets = create_leave_one_fruit_out_residuals(train)
    features = prepare_features(train, spectral_columns)

    selector_parameters = {
        "max_features": 1.0,
        "max_depth": None,
        "min_samples_leaf": 1,
    }
    selector = create_model(
        selector_parameters,
        spectral_columns,
        SELECTION_TREES,
    )
    selector.fit(features, residual_targets)

    feature_names = selector.named_steps["preprocessor"].get_feature_names_out()
    importances = selector.named_steps["model"].feature_importances_
    importance_lookup = dict(zip(feature_names, importances))

    ranked = [
        (channel, float(importance_lookup[f"spectra__mean_{channel}"]))
        for channel in CHANNELS
    ]
    ranked.sort(key=lambda item: (-item[1], CHANNELS.index(item[0])))

    return ranked


# Returns selected channels and their output columns for a requested feature count.
def select_channels(ranking, feature_count):
    if feature_count == len(CHANNELS):
        selected = CHANNELS.copy()
    else:
        selected = [channel for channel, _ in ranking[:feature_count]]

    return selected, [f"mean_{channel}" for channel in selected]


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


# Prepares inner grouped folds and ranks channels independently within each inner training split.
def prepare_inner_folds(train, outer_fold):
    splitter = GroupKFold(n_splits=INNER_SPLITS)
    inner_folds = []
    ranking_records = []

    for inner_fold, (train_indices, validation_indices) in enumerate(
        splitter.split(train, train["brix_value"], train["fruit_group_id"]),
        start=1,
    ):
        inner_train = train.iloc[train_indices].reset_index(drop=True)
        inner_validation = train.iloc[validation_indices].reset_index(drop=True)

        train_groups = set(inner_train["fruit_group_id"])
        validation_groups = set(inner_validation["fruit_group_id"])
        if train_groups.intersection(validation_groups):
            raise ValueError(
                f"Physical-fruit leakage detected in outer fold {outer_fold}, "
                f"inner fold {inner_fold}."
            )

        ranking = rank_spectral_channels(inner_train)
        rank_lookup = {channel: index + 1 for index, (channel, _) in enumerate(ranking)}
        importance_lookup = dict(ranking)

        for channel in CHANNELS:
            rank = rank_lookup[channel]
            record = {
                "selection_stage": "inner_training",
                "outer_fold": outer_fold,
                "inner_fold": inner_fold,
                "rank": rank,
                "channel": channel,
                "feature_column": f"mean_{channel}",
                "importance": importance_lookup[channel],
            }
            for feature_count in FEATURE_COUNTS:
                record[f"selected_top_{feature_count}"] = rank <= feature_count
            ranking_records.append(record)

        inner_folds.append({
            "inner_fold": inner_fold,
            "train": inner_train,
            "validation": inner_validation,
            "ranking": ranking,
            "residual_targets": create_leave_one_fruit_out_residuals(inner_train),
            "baseline": create_baseline_predictions(
                inner_train,
                inner_validation,
            )["variety_mean"],
            "X_train_all": prepare_features(
                inner_train,
                [f"mean_{channel}" for channel in CHANNELS],
            ),
            "X_validation_all": prepare_features(
                inner_validation,
                [f"mean_{channel}" for channel in CHANNELS],
            ),
        })

    return inner_folds, ranking_records


# Tunes one feature count with grouped inner cross-validation and fold-specific channel selection.
def tune_model(train, feature_count, inner_folds):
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

        for inner_data in inner_folds:
            _, selected_columns = select_channels(
                inner_data["ranking"],
                feature_count,
            )
            selected_feature_names = CATEGORICAL_COLUMNS + selected_columns
            X_train = inner_data["X_train_all"][selected_feature_names]
            X_validation = inner_data["X_validation_all"][selected_feature_names]

            model = create_model(
                parameters,
                selected_columns,
                TUNING_TREES,
            )
            model.fit(X_train, inner_data["residual_targets"])
            residual_predictions = model.predict(X_validation)
            predictions = inner_data["baseline"] + residual_predictions

            actual_values.extend(inner_data["validation"]["brix_value"].to_numpy())
            predicted_values.extend(predictions)
            validation_groups.extend(
                inner_data["validation"]["fruit_group_id"].to_numpy()
            )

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


# Runs feature selection and model evaluation across the shared five outer folds.
def run_experiments(frame):
    prediction_records = []
    parameter_records = []
    tuning_records = []
    ranking_records = []
    selected_channel_records = []

    for outer_fold in sorted(frame["fold"].unique()):
        train = frame[frame["fold"] != outer_fold].reset_index(drop=True)
        validation = frame[frame["fold"] == outer_fold].reset_index(drop=True)

        train_groups = set(train["fruit_group_id"])
        validation_groups = set(validation["fruit_group_id"])
        if train_groups.intersection(validation_groups):
            raise ValueError(f"Physical-fruit leakage detected in outer fold {outer_fold}.")

        print(f"\nPreparing outer fold {outer_fold}")
        outer_ranking = rank_spectral_channels(train)
        outer_rank_lookup = {channel: index + 1 for index, (channel, _) in enumerate(outer_ranking)}
        outer_importance_lookup = dict(outer_ranking)

        for channel in CHANNELS:
            rank = outer_rank_lookup[channel]
            record = {
                "selection_stage": "outer_training",
                "outer_fold": outer_fold,
                "inner_fold": np.nan,
                "rank": rank,
                "channel": channel,
                "feature_column": f"mean_{channel}",
                "importance": outer_importance_lookup[channel],
            }
            for feature_count in FEATURE_COUNTS:
                record[f"selected_top_{feature_count}"] = rank <= feature_count
            ranking_records.append(record)

        baseline_predictions = create_baseline_predictions(train, validation)
        inner_folds, inner_rankings = prepare_inner_folds(train, outer_fold)
        ranking_records.extend(inner_rankings)

        for model_name, values in baseline_predictions.items():
            for index, (_, row) in enumerate(validation.iterrows()):
                for feature_count in FEATURE_COUNTS:
                    prediction_records.append({
                        "feature_set": f"top_{feature_count}",
                        "feature_count": feature_count,
                        "fold": outer_fold,
                        "model": model_name,
                        "source_filename": row["source_filename"],
                        "fruit_group_id": row["fruit_group_id"],
                        "fruit_type": row["fruit_type"],
                        "harmonised_variety": row["harmonised_variety"],
                        "brix_actual": row["brix_value"],
                        "brix_predicted": values[index],
                    })

        for feature_count in FEATURE_COUNTS:
            feature_set = f"top_{feature_count}"
            selected_channels, selected_columns = select_channels(
                outer_ranking,
                feature_count,
            )

            best_parameters, inner_score, candidate_results = tune_model(
                train,
                feature_count,
                inner_folds,
            )
            candidate_results.insert(0, "outer_fold", outer_fold)
            candidate_results.insert(0, "feature_set", feature_set)
            tuning_records.extend(candidate_results.to_dict("records"))

            residual_targets = create_leave_one_fruit_out_residuals(train)
            final_model = create_model(
                best_parameters,
                selected_columns,
                FINAL_TREES,
            )

            X_train = prepare_features(train, selected_columns)
            X_validation = prepare_features(validation, selected_columns)
            final_model.fit(X_train, residual_targets)

            baseline = baseline_predictions["variety_mean"]
            residual_predictions = final_model.predict(X_validation)
            predictions = baseline + residual_predictions

            for index, (_, row) in enumerate(validation.iterrows()):
                prediction_records.append({
                    "feature_set": feature_set,
                    "feature_count": feature_count,
                    "fold": outer_fold,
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
                "feature_count": feature_count,
                "fold": outer_fold,
                "selected_channels": ", ".join(selected_channels),
                **best_parameters,
                "inner_cv_rmse": inner_score,
            })

            for channel in selected_channels:
                selected_channel_records.append({
                    "feature_set": feature_set,
                    "feature_count": feature_count,
                    "outer_fold": outer_fold,
                    "selected_rank": outer_rank_lookup[channel],
                    "channel": channel,
                    "feature_column": f"mean_{channel}",
                    "importance": outer_importance_lookup[channel],
                })

            print(
                f"Fold {outer_fold} | {feature_set}: "
                f"channels={selected_channels}, "
                f"parameters={best_parameters}, "
                f"inner CV RMSE={inner_score:.4f}"
            )

    return (
        pd.DataFrame(prediction_records),
        pd.DataFrame(parameter_records),
        pd.DataFrame(tuning_records),
        pd.DataFrame(ranking_records),
        pd.DataFrame(selected_channel_records),
    )


# Saves predictions, metrics, selected parameters and fold-specific channel rankings.
def save_results(predictions, parameters, tuning, rankings, selected_channels, metrics):
    MODELING_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "feature_selection_predictions.csv": predictions,
        "feature_selection_parameters.csv": parameters,
        "feature_selection_tuning_results.csv": tuning,
        "feature_selection_channel_rankings.csv": rankings,
        "feature_selection_selected_channels.csv": selected_channels,
        "feature_selection_metrics.csv": metrics,
    }

    for filename, result_frame in outputs.items():
        result_frame.to_csv(MODELING_DIR / filename, index=False)


# Executes the raw-intensity feature-selection experiment.
def main():
    frame = load_experiment_data()
    (
        predictions,
        parameters,
        tuning,
        rankings,
        selected_channels,
    ) = run_experiments(frame)
    metrics = calculate_metrics(predictions)
    save_results(
        predictions,
        parameters,
        tuning,
        rankings,
        selected_channels,
        metrics,
    )

    physical_metrics = metrics[
        (metrics["evaluation_level"] == "physical_fruit")
        & (metrics["scope"] == "overall")
    ]

    print("\nPHYSICAL-FRUIT-LEVEL OVERALL RESULTS")
    print("------------------------------------")
    print(
        physical_metrics.sort_values(["feature_count", "model"])
        .to_string(index=False)
    )

    print("\nSELECTED CHANNELS BY OUTER FOLD")
    print("--------------------------------")
    print(
        selected_channels.to_string(index=False)
    )

    print("\nSELECTED PARAMETERS")
    print("-------------------")
    print(parameters.to_string(index=False))

    print("\nSaved results:")
    for filename in [
        "feature_selection_predictions.csv",
        "feature_selection_parameters.csv",
        "feature_selection_tuning_results.csv",
        "feature_selection_channel_rankings.csv",
        "feature_selection_selected_channels.csv",
        "feature_selection_metrics.csv",
    ]:
        print(f"outputs/modeling/{filename}")


if __name__ == "__main__":
    main()
