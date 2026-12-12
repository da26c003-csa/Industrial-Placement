# Predicting Fruit Brix 

**Author:** Chatta Srinivas Ashwin\
**Roll Number:** DA26C003

## Project Overview

This project studies whether multispectral light readings can be used to
estimate the sweetness of guavas and mangoes. Sweetness is measured in
degrees Brix (°Brix). The dataset contains readings from 18 light
channels.

The main model is a **variety-aware Extra Trees model**. It uses fruit
type, fruit variety and all 18 raw spectral channels. It is therefore
not a spectra-only model.

## Main Results

The model was evaluated using five fold cross validation grouped by
physical fruit. Samples from the same fruit were kept together to
prevent data leakage.

| Model | Physical fruits | RMSE (°Brix) | MAE (°Brix) | R² |
|---|---:|---:|---:|---:|
| Variety Average Baseline | 213 | 1.834 | 1.379 | 0.886 |
| Variety Aware Extra Trees | 213 | 1.701 | 1.312 | 0.902 |

The main model reduced RMSE by approximately **7.3%** compared with the
variety-average baseline. These are cross-validation results, not the
score of the full-data model saved for the demo application.

## Dataset

| Item | Count |
|---|---:|
| Fruit subsamples | 442 |
| Individual physical fruits | 213 |
| Guava subsamples | 326 |
| Mango subsamples | 116 |
| Spectral channels | 18 |
| White-reference matched subsamples | 440 |
| Subsamples without an eligible white reference | 2 |

The main auditable dataset is
`data/processed/subsample_spectral_features.csv`. It contains one row
per subsample, with fruit and variety details, Brix value, source
filename, measurement information, raw spectral features and
white-reference information.

## Project Workflow

1.  Inspect the original files and their structure.
2.  Check data quality, required fields and unusual readings.
3.  Average repeated readings to create one record per subsample.
4.  Match fruit samples with eligible white-reference measurements.
5.  Build raw-intensity and white-referenced spectral features.
6.  Explore the data and investigate unusual values, reference age and device differences.
7.  Prepare datasets for modelling.
8.  Train and compare baselines, PLS and Extra Trees models.
9.  Evaluate the models using grouped validation by physical fruit.
10. Review errors and prepare the showcase application.

## Main Scripts

| Script | Purpose |
|---|---|
| `inspect_dataset.py` | Reviews the original folders and inspects the file structure. |
| `validate_dataset.py` | Checks required columns, consistency and unusual measurements. |
| `build_analysis_dataset.py` | Creates the one row per subsample analysis table. |
| `match_references.py` | Matches the fruit samples with white reference measurements. |
| `audit_reference_matches.py` | Reviews reference matching and reference age. |
| `build_spectral_features.py` | Creates raw and white referenced spectral features. |
| `explore_spectral_data.py` | Produces exploratory summaries and plots. |
| `investigate_spectral_outliers.py` | Reviews unusual optical density values. |
| `investigate_reference_effects.py` | Examines reference age and device patterns. |
| `build_modeling_dataset.py` | Prepares datasets for model training. |
| `create_experiment_folds.py` | Creates grouped validation folds by physical fruit. |
| `create_final_diagnostic_plots.py` | Creates the final diagnostic plots. |
| `save_showcase_model.py` | Fits and saves the model used by the demonstration app. |
| `app.py` | Runs the Streamlit demonstration. |

## Important Scripts 

Run Streamlit App
` python -m streamlit run app.py `

