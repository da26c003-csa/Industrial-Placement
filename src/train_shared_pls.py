
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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

MAX_COMPONENTS = 15
INNER_SPLITS = 4


# Loads the modelling datasets and their shared outer-fold assignments.
def load_experiment_data():
    datasets = {}

    assignment_path = MODELING_DIR / "outer_fold_assignments.csv"

    if not assignment_path.exists():
        raise FileNotFoundError(f"Missing fold assignments: {assignment_path}")

    assignments = pd.read_csv(assignment_path)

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

        dataset_assignments = assignments[
            assignments["dataset"] == dataset_name
        ][["source_filename", "fold"]]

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

        frame["fold"] = frame["fold"].astype(int)

        if frame["brix_value"].isna().any():
            raise ValueError(f"{dataset_name} contains missing Brix values.")

        if frame["fruit_group_id"].isna().any():
            raise ValueError(f"{dataset_name} contains missing fruit group IDs.")

        datasets[dataset_name] = frame

    return datasets


# Returns the ordered spectral feature columns for a modelling dataset.
def get_feature_columns(dataset_name):
    prefix = "mean" if dataset_name == "raw_intensity" else "od"
    return [f"{prefix}_{channel}" for channel in CHANNELS]


# Creates a PLS regression pipeline with training-fold standardisation.
def create_pls_pipeline(n_components):
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "pls",
            PLSRegression(
                n_components=n_components,
                scale=False,
                max_iter=1000
            )
        )
    ])


# Calculates the RMSE after aggregating predictions by physical fruit.
def calculate_fruit_rmse(actual, predicted, groups):
    frame = pd.DataFrame({
        "fruit_group_id": groups,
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


# Selects the number of PLS components using grouped inner cross-validation.
def select_pls_components(X, y, groups):
    splitter = GroupKFold(n_splits=INNER_SPLITS)
    component_scores = {}

    for n_components in range(1, min(MAX_COMPONENTS, X.shape[1]) + 1):
        fold_scores = []

        for train_indices, validation_indices in splitter.split(
            X,
            y,
            groups
        ):
            X_train = X.iloc[train_indices]
            X_validation = X.iloc[validation_indices]

            y_train = y.iloc[train_indices]
            y_validation = y.iloc[validation_indices]

            train_groups = groups.iloc[train_indices]
            validation_groups = groups.iloc[validation_indices]

            if train_groups.nunique() < 2:
                continue

            if n_components > min(X_train.shape[0] - 1, X_train.shape[1]):
                continue

            model = create_pls_pipeline(n_components)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(X_train, y_train)

            predictions = model.predict(X_validation).reshape(-1)

            fold_rmse = calculate_fruit_rmse(
                y_validation,
                predictions,
                validation_groups
            )

            fold_scores.append(fold_rmse)

        if fold_scores:
            component_scores[n_components] = float(np.mean(fold_scores))

    if not component_scores:
        raise ValueError("PLS component selection produced no valid results.")

    selected_components = min(
        component_scores,
        key=component_scores.get
    )

    return selected_components, component_scores


# Generates training-fold mean predictions with a variety-aware fallback.
def create_baseline_predictions(train, validation):
    overall_mean = train["brix_value"].mean()

    fruit_type_means = train.groupby("fruit_type")[
        "brix_value"
    ].mean().to_dict()

    variety_means = train.groupby("harmonised_variety")[
        "brix_value"
    ].mean().to_dict()

    predictions = {}

    predictions["training_mean"] = np.full(
        len(validation),
        overall_mean
    )

    predictions["fruit_type_mean"] = validation[
        "fruit_type"
    ].map(fruit_type_means).fillna(overall_mean).to_numpy()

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


# Evaluates the predictions at subsample and physical-fruit levels.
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
                    actual = scoped_frame["brix_actual"]
                    predicted = scoped_frame["brix_predicted"]

                    if len(scoped_frame) == 0:
                        continue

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


# Runs the shared five-fold PLS experiment for all three datasets.
def run_experiments(datasets):
    prediction_records = []
    component_records = []

    for dataset_name, frame in datasets.items():
        print(f"\nProcessing {dataset_name}")

        feature_columns = get_feature_columns(dataset_name)
        missing_features = set(feature_columns) - set(frame.columns)

        if missing_features:
            raise ValueError(
                f"{dataset_name} is missing features: {sorted(missing_features)}"
            )

        if frame[feature_columns].isna().any().any():
            raise ValueError(
                f"{dataset_name} contains missing spectral feature values."
            )

        if not np.isfinite(frame[feature_columns].to_numpy()).all():
            raise ValueError(
                f"{dataset_name} contains non-finite spectral feature values."
            )

        for fold in sorted(frame["fold"].unique()):
            train = frame[frame["fold"] != fold].copy()
            validation = frame[frame["fold"] == fold].copy()

            train_groups = set(train["fruit_group_id"])
            validation_groups = set(validation["fruit_group_id"])

            if train_groups.intersection(validation_groups):
                raise ValueError(
                    f"Physical-fruit leakage detected in fold {fold}."
                )

            X_train = train[feature_columns]
            X_validation = validation[feature_columns]

            y_train = train["brix_value"]
            y_validation = validation["brix_value"]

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

            selected_components, component_scores = select_pls_components(
                X_train.reset_index(drop=True),
                y_train.reset_index(drop=True),
                train["fruit_group_id"].reset_index(drop=True)
            )

            pls_model = create_pls_pipeline(selected_components)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                pls_model.fit(X_train, y_train)

            pls_predictions = pls_model.predict(
                X_validation
            ).reshape(-1)

            for index, (_, row) in enumerate(validation.iterrows()):
                prediction_records.append({
                    "dataset": dataset_name,
                    "fold": fold,
                    "model": "pls_regression",
                    "source_filename": row["source_filename"],
                    "fruit_group_id": row["fruit_group_id"],
                    "fruit_type": row["fruit_type"],
                    "harmonised_variety": row["harmonised_variety"],
                    "brix_actual": row["brix_value"],
                    "brix_predicted": pls_predictions[index]
                })

            component_records.append({
                "dataset": dataset_name,
                "fold": fold,
                "selected_components": selected_components,
                "inner_cv_rmse": component_scores[selected_components]
            })

            print(
                f"Fold {fold}: training samples={len(train)}, "
                f"validation samples={len(validation)}, "
                f"selected components={selected_components}"
            )

    return (
        pd.DataFrame(prediction_records),
        pd.DataFrame(component_records)
    )


# Saves predictions, selected components and evaluation metrics.
def save_results(predictions, components, metrics):
    MODELING_DIR.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        MODELING_DIR / "shared_pls_predictions.csv",
        index=False
    )

    components.to_csv(
        MODELING_DIR / "shared_pls_selected_components.csv",
        index=False
    )

    metrics.to_csv(
        MODELING_DIR / "shared_pls_metrics.csv",
        index=False
    )


# Executes the shared-fold PLS benchmark.
def main():
    datasets = load_experiment_data()

    predictions, components = run_experiments(datasets)

    metrics = calculate_metrics(predictions)

    save_results(predictions, components, metrics)

    fruit_metrics = metrics[
        metrics["evaluation_level"] == "physical_fruit"
    ]

    print("\nPHYSICAL-FRUIT-LEVEL RESULTS")
    print("--------------------------------")
    print(
        fruit_metrics[
            fruit_metrics["scope"] == "overall"
        ].sort_values(["dataset", "model"]).to_string(index=False)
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

    print("\nSelected PLS components:")
    print(components.to_string(index=False))

    print("\nSaved results:")
    print("outputs/modeling/shared_pls_predictions.csv")
    print("outputs/modeling/shared_pls_selected_components.csv")
    print("outputs/modeling/shared_pls_metrics.csv")


if __name__ == "__main__":
    main()
