
import sys
import joblib
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from train_variety_aware_extra_trees import (
    load_experiment_data,
    get_spectral_columns,
    prepare_features,
    create_baseline_predictions,
    create_leave_one_fruit_out_residuals,
    create_model,
    tune_model,
    FINAL_TREES,
    MODELING_DIR,
)

MODEL_DIR = PROJECT_ROOT / "outputs" / "showcase"
MODEL_PATH = MODEL_DIR / "variety_aware_extra_trees.joblib"


# Trains and saves the final variety-aware model for the showcase.
def main():
    datasets = load_experiment_data()
    train = datasets["raw_intensity"].reset_index(drop=True)

    spectral_columns = get_spectral_columns("raw_intensity")

    best_parameters, inner_score, tuning_results = tune_model(
        train,
        "raw_intensity",
        spectral_columns
    )

    residual_targets = create_leave_one_fruit_out_residuals(train)

    model = create_model(
        best_parameters,
        spectral_columns,
        FINAL_TREES
    )

    features = prepare_features(train, spectral_columns)
    model.fit(features, residual_targets)

    variety_means = train.groupby(
        "harmonised_variety"
    )["brix_value"].mean().to_dict()

    fruit_type_means = train.groupby(
        "fruit_type"
    )["brix_value"].mean().to_dict()

    artifact = {
        "model": model,
        "spectral_columns": spectral_columns,
        "categorical_columns": ["fruit_type", "harmonised_variety"],
        "variety_means": variety_means,
        "fruit_type_means": fruit_type_means,
        "overall_mean": float(train["brix_value"].mean()),
        "best_parameters": best_parameters,
        "inner_cv_rmse": inner_score,
        "training_subsamples": len(train),
        "training_fruits": train["fruit_group_id"].nunique(),
        "random_state": 42,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)

    tuning_results.to_csv(
        MODEL_DIR / "showcase_model_tuning_results.csv",
        index=False
    )

    print("\nSHOWCASE MODEL SAVED")
    print("------------------------------")
    print("Model:", MODEL_PATH)
    print("Training subsamples:", len(train))
    print("Physical fruits:", train["fruit_group_id"].nunique())
    print("Spectral features:", len(spectral_columns))
    print("Selected parameters:", best_parameters)
    print("Inner grouped CV RMSE:", round(inner_score, 4))


if __name__ == "__main__":
    main()
