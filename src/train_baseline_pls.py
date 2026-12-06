
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "modeling"

DATASETS = {
    "raw_intensity": "modeling_raw_intensity.csv",
    "white_referenced": "modeling_white_referenced.csv",
    "recent_reference": "modeling_recent_reference.csv",
}

CHANNEL_ORDER = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "R", "I", "S", "J",
    "T", "U", "V", "W", "K", "L"
]


# Loads a modelling dataset and identifies its spectral feature columns.
def load_dataset(filename, dataset_name):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    prefix = "mean_" if dataset_name == "raw_intensity" else "od_"
    feature_columns = [f"{prefix}{channel}" for channel in CHANNEL_ORDER]

    missing = [column for column in feature_columns if column not in df.columns]

    if missing:
        raise ValueError(f"Missing spectral features: {missing}")

    required_columns = [
        "fruit_group_id",
        "fruit_type",
        "harmonised_variety",
        "brix_value"
    ]

    if df[required_columns].isna().any().any():
        raise ValueError("Missing values found in required modelling columns.")

    if df.duplicated(["fruit_group_id", "subsample_number"]).any():
        raise ValueError("Duplicate physical-fruit subsamples detected.")

    if df[feature_columns].isna().any().any():
        raise ValueError("Missing values found in spectral features.")

    return df, feature_columns


# Calculates regression metrics for a set of predictions.
def calculate_metrics(y_true, y_pred):
    return {
        "samples": len(y_true),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred))
        if len(y_true) >= 2 and np.var(y_true) > 0
        else np.nan
    }


# Creates baseline predictions using only information from the training fold.
def create_baseline_predictions(train_df, test_df):
    y_train = train_df["brix_value"]
    overall_mean = y_train.mean()

    type_means = train_df.groupby("fruit_type")["brix_value"].mean()
    variety_means = train_df.groupby("harmonised_variety")["brix_value"].mean()

    type_predictions = test_df["fruit_type"].map(type_means).fillna(overall_mean)

    variety_predictions = test_df["harmonised_variety"].map(variety_means)
    variety_predictions = variety_predictions.fillna(type_predictions)

    return {
        "training_mean": np.full(len(test_df), overall_mean),
        "fruit_type_mean": type_predictions.to_numpy(),
        "variety_mean": variety_predictions.to_numpy()
    }


# Selects the number of PLS components using grouped inner cross-validation.
def select_pls_components(X, y, groups, max_components=15):
    inner_cv = GroupKFold(n_splits=4)
    component_scores = {}

    for components in range(1, min(max_components, X.shape[1]) + 1):
        fold_scores = []

        for train_index, validation_index in inner_cv.split(X, y, groups):
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("pls", PLSRegression(
                    n_components=components,
                    scale=False,
                    max_iter=1000
                ))
            ])

            model.fit(X[train_index], y[train_index])
            predictions = model.predict(X[validation_index]).ravel()

            rmse = np.sqrt(
                mean_squared_error(y[validation_index], predictions)
            )
            fold_scores.append(rmse)

        component_scores[components] = np.mean(fold_scores)

    return min(component_scores, key=component_scores.get), component_scores


# Evaluates baselines and tuned PLS using five-fold physical-fruit-grouped validation.
def evaluate_dataset(df, feature_columns, dataset_name):
    X = df[feature_columns].to_numpy(dtype=float)
    y = df["brix_value"].to_numpy(dtype=float)
    groups = df["fruit_group_id"].to_numpy()

    outer_cv = GroupKFold(n_splits=5)

    prediction_records = []
    selected_components = []

    for fold, (train_index, test_index) in enumerate(
        outer_cv.split(X, y, groups),
        start=1
    ):
        train_df = df.iloc[train_index]
        test_df = df.iloc[test_index]

        X_train = X[train_index]
        X_test = X[test_index]
        y_train = y[train_index]

        train_groups = groups[train_index]
        test_groups = groups[test_index]

        if set(train_groups).intersection(set(test_groups)):
            raise ValueError(f"Physical-fruit leakage detected in fold {fold}.")

        baseline_predictions = create_baseline_predictions(
            train_df,
            test_df
        )

        for model_name, predictions in baseline_predictions.items():
            for index, prediction in enumerate(predictions):
                prediction_records.append({
                    "dataset": dataset_name,
                    "fold": fold,
                    "model": model_name,
                    "fruit_group_id": test_df.iloc[index]["fruit_group_id"],
                    "fruit_type": test_df.iloc[index]["fruit_type"],
                    "variety": test_df.iloc[index]["harmonised_variety"],
                    "brix_actual": y[test_index[index]],
                    "brix_predicted": prediction,
                    "pls_components": np.nan
                })

        best_components, component_scores = select_pls_components(
            X_train,
            y_train,
            train_groups
        )

        pls_model = Pipeline([
            ("scaler", StandardScaler()),
            ("pls", PLSRegression(
                n_components=best_components,
                scale=False,
                max_iter=1000
            ))
        ])

        pls_model.fit(X_train, y_train)
        pls_predictions = pls_model.predict(X_test).ravel()

        selected_components.append({
            "dataset": dataset_name,
            "fold": fold,
            "selected_components": best_components,
            "inner_cv_rmse": component_scores[best_components]
        })

        for index, prediction in enumerate(pls_predictions):
            prediction_records.append({
                "dataset": dataset_name,
                "fold": fold,
                "model": "pls_regression",
                "fruit_group_id": test_df.iloc[index]["fruit_group_id"],
                "fruit_type": test_df.iloc[index]["fruit_type"],
                "variety": test_df.iloc[index]["harmonised_variety"],
                "brix_actual": y[test_index[index]],
                "brix_predicted": prediction,
                "pls_components": best_components
            })

        print(
            f"{dataset_name} | Fold {fold}/5 | "
            f"PLS components: {best_components}"
        )

    predictions_df = pd.DataFrame(prediction_records)
    component_df = pd.DataFrame(selected_components)

    return predictions_df, component_df


# Summarises out-of-fold metrics overall and by fruit type and variety.
def build_metrics_table(predictions_df):
    metric_records = []

    for model_name, model_df in predictions_df.groupby("model"):
        scopes = [("overall", model_df)]

        for fruit_type, group_df in model_df.groupby("fruit_type"):
            scopes.append((f"fruit_type:{fruit_type}", group_df))

        for variety, group_df in model_df.groupby("variety"):
            scopes.append((f"variety:{variety}", group_df))

        for scope, group_df in scopes:
            metrics = calculate_metrics(
                group_df["brix_actual"].to_numpy(),
                group_df["brix_predicted"].to_numpy()
            )

            metric_records.append({
                "model": model_name,
                "scope": scope,
                **metrics
            })

    return pd.DataFrame(metric_records)


# Runs model evaluation across all prepared datasets and saves the results.
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    all_components = []
    all_metrics = []

    for dataset_name, filename in DATASETS.items():
        print(f"\nProcessing dataset: {dataset_name}")

        df, feature_columns = load_dataset(filename, dataset_name)

        print(
            f"Samples: {len(df)} | "
            f"Physical fruits: {df['fruit_group_id'].nunique()} | "
            f"Features: {len(feature_columns)}"
        )

        predictions_df, components_df = evaluate_dataset(
            df,
            feature_columns,
            dataset_name
        )

        metrics_df = build_metrics_table(predictions_df)
        metrics_df.insert(0, "dataset", dataset_name)
        
        all_predictions.append(predictions_df)
        all_components.append(components_df)
        all_metrics.append(metrics_df)

    predictions_output = pd.concat(all_predictions, ignore_index=True)
    components_output = pd.concat(all_components, ignore_index=True)
    metrics_output = pd.concat(all_metrics, ignore_index=True)

    predictions_output.to_csv(
        OUTPUT_DIR / "baseline_pls_predictions.csv",
        index=False
    )

    components_output.to_csv(
        OUTPUT_DIR / "pls_selected_components.csv",
        index=False
    )

    metrics_output.to_csv(
        OUTPUT_DIR / "baseline_pls_metrics.csv",
        index=False
    )

    print("\nModel evaluation completed.")
    print(f"Results saved to: {OUTPUT_DIR}")

    print("\nOverall out-of-fold results:")
    print(
        metrics_output[
            metrics_output["scope"] == "overall"
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
