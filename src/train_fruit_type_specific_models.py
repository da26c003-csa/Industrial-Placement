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

CATEGORICAL_COLUMNS = ["harmonised_variety"]
FRUIT_TYPES = ["Guava", "Mango"]
FEATURE_COUNTS = [18, 12, 9, 6, 3]
INNER_SPLITS = 4
TUNING_TREES = 200
FINAL_TREES = 400
SELECTION_TREES = 400
RANDOM_STATE = 42

MAX_FEATURES_OPTIONS = [1.0, "sqrt"]
MAX_DEPTH_OPTIONS = [None, 15]
MIN_SAMPLES_LEAF_OPTIONS = [1, 2]


# Loads raw-intensity samples, shared fold assignments and the shared-model benchmark predictions.
def load_experiment_data():
    data_path = PROCESSED_DIR / "modeling_raw_intensity.csv"
    assignment_path = MODELING_DIR / "outer_fold_assignments.csv"
    benchmark_path = MODELING_DIR / "feature_selection_predictions.csv"

    for path in [data_path, assignment_path, benchmark_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    frame = pd.read_csv(data_path)
    assignments = pd.read_csv(assignment_path)
    benchmark = pd.read_csv(benchmark_path)

    required_columns = {
        "source_filename", "fruit_group_id", "fruit_type",
        "harmonised_variety", "brix_value"
    }
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"Raw-intensity dataset is missing columns: {sorted(missing)}")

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

    if frame["fold"].isna().any() or frame["fruit_group_id_assignment"].isna().any():
        raise ValueError("One or more samples have incomplete outer-fold assignments.")

    if not (
        frame["fruit_group_id"].astype(str)
        == frame["fruit_group_id_assignment"].astype(str)
    ).all():
        raise ValueError("Dataset and fold assignments disagree on physical-fruit IDs.")

    frame["fold"] = frame["fold"].astype(int)
    frame["brix_value"] = pd.to_numeric(frame["brix_value"], errors="raise")
    frame = frame.drop(columns=["fruit_group_id_assignment"]).reset_index(drop=True)

    if set(frame["fold"].unique()) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected exactly five outer folds numbered 1 through 5.")

    if (frame.groupby("fruit_group_id")["fold"].nunique() > 1).any():
        raise ValueError("A physical fruit appears in more than one outer fold.")

    spectral_columns = [f"mean_{channel}" for channel in CHANNELS]
    missing_features = set(spectral_columns) - set(frame.columns)
    if missing_features:
        raise ValueError(f"Raw-intensity dataset is missing features: {sorted(missing_features)}")

    benchmark = benchmark[
        (benchmark["feature_set"] == "top_18")
        & (benchmark["model"].isin(["variety_mean", "variety_aware_extra_trees"]))
    ].copy()

    if benchmark.empty:
        raise ValueError("No shared top-18 benchmark predictions found.")

    if benchmark.duplicated(["model", "source_filename"]).any():
        raise ValueError("Shared benchmark contains duplicate predictions per sample.")

    expected_files = set(frame["source_filename"])
    for model_name in ["variety_mean", "variety_aware_extra_trees"]:
        observed = set(benchmark.loc[benchmark["model"] == model_name, "source_filename"])
        if observed != expected_files:
            raise ValueError(f"Shared benchmark coverage is incomplete for {model_name}.")

    benchmark = benchmark.rename(columns={
        "feature_set": "configuration",
        "feature_count": "feature_count",
        "model": "model",
        "brix_actual": "brix_actual",
        "brix_predicted": "brix_predicted",
    })
    benchmark["configuration"] = "shared_top_18"
    benchmark["feature_count"] = 18
    benchmark["model"] = benchmark["model"].map({
        "variety_mean": "shared_variety_mean_baseline",
        "variety_aware_extra_trees": "shared_variety_aware_extra_trees",
    })

    print(f"Raw-intensity samples: {len(frame)}")
    print(f"Physical fruits: {frame['fruit_group_id'].nunique()}")
    for fruit_type in FRUIT_TYPES:
        subset = frame[frame["fruit_type"] == fruit_type]
        print(
            f"{fruit_type}: {len(subset)} subsamples, "
            f"{subset['fruit_group_id'].nunique()} physical fruits"
        )

    return frame, benchmark


# Prepares variety and spectral features for a fruit-type-specific model.
def prepare_features(frame, spectral_columns):
    features = frame[CATEGORICAL_COLUMNS + spectral_columns].copy()
    features["harmonised_variety"] = (
        features["harmonised_variety"].fillna("Unknown").astype(str)
    )

    for column in spectral_columns:
        features[column] = pd.to_numeric(features[column], errors="raise")

    if features[spectral_columns].isna().any().any():
        raise ValueError("Missing spectral values found in model features.")

    if not np.isfinite(features[spectral_columns].to_numpy()).all():
        raise ValueError("Non-finite spectral values found in model features.")

    return features


# Calculates a variety-mean baseline using only the supplied training fruits.
def create_baseline_predictions(train, validation):
    type_mean = train["brix_value"].mean()
    variety_means = train.groupby("harmonised_variety")["brix_value"].mean().to_dict()
    predictions = []

    for _, row in validation.iterrows():
        variety = row["harmonised_variety"]
        if pd.notna(variety) and variety in variety_means:
            predictions.append(variety_means[variety])
        else:
            predictions.append(type_mean)

    return np.asarray(predictions, dtype=float)


# Calculates residual targets from baselines that exclude each physical fruit.
def create_leave_one_fruit_out_residuals(train):
    residuals = []

    for _, row in train.iterrows():
        reference = train[train["fruit_group_id"] != row["fruit_group_id"]]
        if reference.empty:
            raise ValueError("Cannot calculate leave-one-fruit-out baseline.")

        variety = row["harmonised_variety"]
        if pd.notna(variety):
            variety_reference = reference[reference["harmonised_variety"] == variety]
        else:
            variety_reference = pd.DataFrame()

        if not variety_reference.empty:
            baseline = variety_reference["brix_value"].mean()
        else:
            baseline = reference["brix_value"].mean()

        residuals.append(row["brix_value"] - baseline)

    return np.asarray(residuals, dtype=float)


# Builds the one-hot-encoded variety and spectral Extra Trees regression pipeline.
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


# Ranks spectral channels using only the supplied training physical fruits.
def rank_spectral_channels(train):
    spectral_columns = [f"mean_{channel}" for channel in CHANNELS]
    residual_targets = create_leave_one_fruit_out_residuals(train)
    features = prepare_features(train, spectral_columns)
    selector = create_model(
        {"max_features": 1.0, "max_depth": None, "min_samples_leaf": 1},
        spectral_columns,
        SELECTION_TREES,
    )
    selector.fit(features, residual_targets)

    feature_names = selector.named_steps["preprocessor"].get_feature_names_out()
    importances = selector.named_steps["model"].feature_importances_
    importance_lookup = dict(zip(feature_names, importances))
    ranking = [
        (channel, float(importance_lookup[f"spectra__mean_{channel}"]))
        for channel in CHANNELS
    ]
    ranking.sort(key=lambda item: (-item[1], CHANNELS.index(item[0])))
    return ranking


# Returns the selected channels and their corresponding feature columns.
def select_channels(ranking, feature_count):
    selected = CHANNELS.copy() if feature_count == len(CHANNELS) else [
        channel for channel, _ in ranking[:feature_count]
    ]
    return selected, [f"mean_{channel}" for channel in selected]


# Calculates RMSE after averaging predictions for each physical fruit.
def calculate_fruit_rmse(actual, predicted, groups):
    result = pd.DataFrame({
        "fruit_group_id": np.asarray(groups),
        "actual": np.asarray(actual).reshape(-1),
        "predicted": np.asarray(predicted).reshape(-1),
    })
    aggregated = result.groupby("fruit_group_id").agg(
        actual=("actual", "mean"),
        predicted=("predicted", "mean"),
    )
    return float(np.sqrt(mean_squared_error(aggregated["actual"], aggregated["predicted"])))


# Prepares inner grouped folds and ranks channels independently within each inner training split.
def prepare_inner_folds(train, outer_fold, fruit_type):
    splitter = GroupKFold(n_splits=INNER_SPLITS)
    inner_folds = []

    for inner_fold, (train_indices, validation_indices) in enumerate(
        splitter.split(train, train["brix_value"], train["fruit_group_id"]),
        start=1,
    ):
        inner_train = train.iloc[train_indices].reset_index(drop=True)
        inner_validation = train.iloc[validation_indices].reset_index(drop=True)

        if set(inner_train["fruit_group_id"]).intersection(
            set(inner_validation["fruit_group_id"])
        ):
            raise ValueError(
                f"Physical-fruit leakage in {fruit_type}, outer fold {outer_fold}, "
                f"inner fold {inner_fold}."
            )

        ranking = rank_spectral_channels(inner_train)
        all_columns = [f"mean_{channel}" for channel in CHANNELS]
        inner_folds.append({
            "inner_fold": inner_fold,
            "train": inner_train,
            "validation": inner_validation,
            "ranking": ranking,
            "residual_targets": create_leave_one_fruit_out_residuals(inner_train),
            "baseline": create_baseline_predictions(inner_train, inner_validation),
            "X_train_all": prepare_features(inner_train, all_columns),
            "X_validation_all": prepare_features(inner_validation, all_columns),
        })

    return inner_folds


# Tunes model hyperparameters using physical-fruit-grouped inner cross-validation.
def tune_model(feature_count, inner_folds):
    candidate_results = []

    for max_features, max_depth, min_samples_leaf in product(
        MAX_FEATURES_OPTIONS,
        MAX_DEPTH_OPTIONS,
        MIN_SAMPLES_LEAF_OPTIONS,
    ):
        parameters = {
            "max_features": max_features,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
        }
        actual_values = []
        predicted_values = []
        validation_groups = []

        for inner_data in inner_folds:
            _, selected_columns = select_channels(inner_data["ranking"], feature_count)
            feature_names = CATEGORICAL_COLUMNS + selected_columns
            model = create_model(parameters, selected_columns, TUNING_TREES)
            model.fit(
                inner_data["X_train_all"][feature_names],
                inner_data["residual_targets"],
            )
            residual_predictions = model.predict(
                inner_data["X_validation_all"][feature_names]
            )
            predictions = inner_data["baseline"] + residual_predictions

            actual_values.extend(inner_data["validation"]["brix_value"].to_numpy())
            predicted_values.extend(predictions)
            validation_groups.extend(
                inner_data["validation"]["fruit_group_id"].to_numpy()
            )

        score = calculate_fruit_rmse(actual_values, predicted_values, validation_groups)
        candidate_results.append({**parameters, "inner_cv_rmse": score})

    best_result = min(candidate_results, key=lambda result: result["inner_cv_rmse"])
    best_parameters = {
        "max_features": best_result["max_features"],
        "max_depth": best_result["max_depth"],
        "min_samples_leaf": best_result["min_samples_leaf"],
    }
    return best_parameters, best_result["inner_cv_rmse"], pd.DataFrame(candidate_results)


# Calculates physical-fruit-level and outer-fold metrics for all model configurations.
def calculate_metrics(predictions):
    records = []
    model_frame = predictions.copy()
    for configuration in model_frame["configuration"].unique():
        config_frame = model_frame[model_frame["configuration"] == configuration]
        for model_name in config_frame["model"].unique():
            current = config_frame[config_frame["model"] == model_name]
            for fold_value in ["all", 1, 2, 3, 4, 5]:
                fold_frame = current if fold_value == "all" else current[current["fold"] == fold_value]
                if fold_frame.empty:
                    continue
                fruit_frame = fold_frame.groupby("fruit_group_id", as_index=False).agg(
                    brix_actual=("brix_actual", "mean"),
                    brix_predicted=("brix_predicted", "mean"),
                    fruit_type=("fruit_type", "first"),
                    harmonised_variety=("harmonised_variety", "first"),
                )
                scopes = [("overall", fruit_frame)]
                for fruit_type in sorted(fruit_frame["fruit_type"].dropna().unique()):
                    scopes.append((
                        f"fruit_type:{fruit_type}",
                        fruit_frame[fruit_frame["fruit_type"] == fruit_type],
                    ))
                for variety in sorted(fruit_frame["harmonised_variety"].dropna().unique()):
                    scopes.append((
                        f"variety:{variety}",
                        fruit_frame[fruit_frame["harmonised_variety"] == variety],
                    ))

                for scope, scoped in scopes:
                    if scoped.empty:
                        continue
                    actual = scoped["brix_actual"]
                    predicted = scoped["brix_predicted"]
                    records.append({
                        "configuration": configuration,
                        "model": model_name,
                        "fold": fold_value,
                        "scope": scope,
                        "physical_fruits": len(scoped),
                        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
                        "mae": mean_absolute_error(actual, predicted),
                        "r2": r2_score(actual, predicted) if len(scoped) >= 2 else np.nan,
                    })
    return pd.DataFrame(records)


# Runs separate nested grouped experiments for Guava and Mango using the shared outer folds.
def run_experiments(frame):
    prediction_records = []
    parameter_records = []
    tuning_records = []
    ranking_records = []
    selected_records = []

    for fruit_type in FRUIT_TYPES:
        type_frame = frame[frame["fruit_type"] == fruit_type].reset_index(drop=True)
        print(f"\n{'=' * 72}\nFRUIT-TYPE-SPECIFIC EXPERIMENT: {fruit_type}\n{'=' * 72}")
        print(
            f"Samples: {len(type_frame)} | "
            f"Physical fruits: {type_frame['fruit_group_id'].nunique()}"
        )

        if type_frame["fruit_group_id"].nunique() < INNER_SPLITS + 1:
            raise ValueError(f"Insufficient physical fruits for grouped tuning: {fruit_type}")

        for outer_fold in sorted(type_frame["fold"].unique()):
            train = type_frame[type_frame["fold"] != outer_fold].reset_index(drop=True)
            validation = type_frame[type_frame["fold"] == outer_fold].reset_index(drop=True)

            if set(train["fruit_group_id"]).intersection(set(validation["fruit_group_id"])):
                raise ValueError(f"Physical-fruit leakage in {fruit_type}, outer fold {outer_fold}.")

            print(f"\n{fruit_type} | Preparing outer fold {outer_fold}")
            outer_ranking = rank_spectral_channels(train)
            rank_lookup = {channel: rank for rank, (channel, _) in enumerate(outer_ranking, start=1)}
            importance_lookup = dict(outer_ranking)

            for channel in CHANNELS:
                ranking_records.append({
                    "fruit_type": fruit_type,
                    "outer_fold": outer_fold,
                    "channel": channel,
                    "rank": rank_lookup[channel],
                    "importance": importance_lookup[channel],
                })

            inner_folds = prepare_inner_folds(train, outer_fold, fruit_type)
            baseline = create_baseline_predictions(train, validation)
            residual_targets = create_leave_one_fruit_out_residuals(train)

            for feature_count in FEATURE_COUNTS:
                configuration = f"{fruit_type.lower()}_top_{feature_count}"
                selected_channels, selected_columns = select_channels(outer_ranking, feature_count)
                best_parameters, inner_score, candidates = tune_model(feature_count, inner_folds)
                candidates.insert(0, "fruit_type", fruit_type)
                candidates.insert(1, "outer_fold", outer_fold)
                candidates.insert(2, "feature_count", feature_count)
                tuning_records.extend(candidates.to_dict("records"))

                final_model = create_model(best_parameters, selected_columns, FINAL_TREES)
                X_train = prepare_features(train, selected_columns)
                X_validation = prepare_features(validation, selected_columns)
                final_model.fit(X_train, residual_targets)
                predictions = baseline + final_model.predict(X_validation)

                for index, (_, row) in enumerate(validation.iterrows()):
                    prediction_records.append({
                        "configuration": configuration,
                        "feature_count": feature_count,
                        "fold": outer_fold,
                        "model": "fruit_type_specific_extra_trees",
                        "source_filename": row["source_filename"],
                        "fruit_group_id": row["fruit_group_id"],
                        "fruit_type": row["fruit_type"],
                        "harmonised_variety": row["harmonised_variety"],
                        "brix_actual": row["brix_value"],
                        "brix_predicted": predictions[index],
                    })

                parameter_records.append({
                    "fruit_type": fruit_type,
                    "outer_fold": outer_fold,
                    "feature_count": feature_count,
                    "selected_channels": ", ".join(selected_channels),
                    **best_parameters,
                    "inner_cv_rmse": inner_score,
                })

                for rank, channel in enumerate(selected_channels, start=1):
                    selected_records.append({
                        "fruit_type": fruit_type,
                        "outer_fold": outer_fold,
                        "feature_count": feature_count,
                        "selected_rank": rank,
                        "channel": channel,
                        "importance": importance_lookup[channel],
                    })

                print(
                    f"{fruit_type} fold {outer_fold} | top {feature_count}: "
                    f"inner RMSE={inner_score:.4f} | channels={selected_channels}"
                )

    return (
        pd.DataFrame(prediction_records),
        pd.DataFrame(parameter_records),
        pd.DataFrame(tuning_records),
        pd.DataFrame(ranking_records),
        pd.DataFrame(selected_records),
    )


# Saves all fruit-type-specific experiment outputs and the shared-model benchmark comparison.
def save_results(predictions, benchmark, parameters, tuning, rankings, selected, metrics):
    MODELING_DIR.mkdir(parents=True, exist_ok=True)
    combined_predictions = pd.concat([benchmark, predictions], ignore_index=True, sort=False)

    outputs = {
        "fruit_type_specific_predictions.csv": combined_predictions,
        "fruit_type_specific_model_predictions.csv": predictions,
        "fruit_type_specific_parameters.csv": parameters,
        "fruit_type_specific_tuning_results.csv": tuning,
        "fruit_type_specific_channel_rankings.csv": rankings,
        "fruit_type_specific_selected_channels.csv": selected,
        "fruit_type_specific_metrics.csv": metrics,
    }

    for filename, result_frame in outputs.items():
        result_frame.to_csv(MODELING_DIR / filename, index=False)


# Executes the Guava- and Mango-specific nested grouped model experiments.
def main():
    frame, benchmark = load_experiment_data()
    predictions, parameters, tuning, rankings, selected = run_experiments(frame)
    combined_predictions = pd.concat([benchmark, predictions], ignore_index=True, sort=False)
    metrics = calculate_metrics(combined_predictions)
    save_results(predictions, benchmark, parameters, tuning, rankings, selected, metrics)

    overall = metrics[(metrics["fold"] == "all") & (metrics["scope"] == "overall")]
    print("\nPHYSICAL-FRUIT-LEVEL OVERALL COMPARISON")
    print("---------------------------------------")
    print(overall.sort_values(["configuration", "model"]).to_string(index=False))

    by_type = metrics[
        (metrics["fold"] == "all")
        & metrics["scope"].str.startswith("fruit_type:")
    ]
    print("\nPERFORMANCE BY FRUIT TYPE")
    print("-------------------------")
    print(by_type.sort_values(["scope", "configuration", "model"]).to_string(index=False))

    print("\nSaved results:")
    for filename in [
        "fruit_type_specific_predictions.csv",
        "fruit_type_specific_model_predictions.csv",
        "fruit_type_specific_parameters.csv",
        "fruit_type_specific_tuning_results.csv",
        "fruit_type_specific_channel_rankings.csv",
        "fruit_type_specific_selected_channels.csv",
        "fruit_type_specific_metrics.csv",
    ]:
        print(f"outputs/modeling/{filename}")


if __name__ == "__main__":
    main()
