<!-- Copyright (c) 2026 Freek van den Berg -->
(c) 2026 Freek van den Berg

# Machine Learning Model Evaluation: Classification and Regression

A configurable Python project for comparing classification and regression
algorithms on supervised datasets. The pipeline evaluates the same prepared
dataset with both task formulations, saves numerical results, generates every
visualization in English and Dutch, and creates two self-contained HTML reports.

## Features

- Multiple datasets configured through `datasets.config`.
- CSV loading with automatic separator detection.
- Classification and regression model evaluation.
- Train/test evaluation and cross-validation.
- CSV result tables and confusion matrices.
- Two complete visualization sets: English and Dutch.
- Separate English and Dutch HTML reports, each embedding only its own figures.
- Dutch confusion-matrix tables and Dutch confusion-matrix plots.
- Verified ZIP archiving followed by removal of the unzipped result directory.

## Project structure

```text
project/
├── main.py
├── datasets.config
├── dataset.py
├── models.py
├── evaluation.py
├── results_saver.py
├── visualization.py
├── visualization_nl.py
├── html_report_generator.py
├── html_report_generator_nl.py
├── results_archiver.py
├── requirements.txt
└── README.md
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `main.py` | Coordinates dataset loading, model evaluation, visualizations, reports and archiving. |
| `datasets.config` | Defines each dataset's CSV path or URL, target column and output directory. |
| `dataset.py` | Loads, inspects, prepares and splits the dataset. |
| `models.py` | Defines the classification and regression estimators. |
| `evaluation.py` | Trains models and calculates metrics, predictions and confusion matrices. |
| `results_saver.py` | Saves result tables and confusion matrices as CSV files. |
| `visualization.py` | Generates the English PNG visualizations (`*_en.png`). |
| `visualization_nl.py` | Legacy compatibility module; the main workflow no longer generates Dutch PNG files. |
| `html_report_generator.py` | Generates the English report and embeds the English PNG figures. |
| `html_report_generator_nl.py` | Generates the Dutch report, embeds the same English PNG figures and includes Dutch-labelled confusion-matrix tables. |
| `results_archiver.py` | Creates and verifies a ZIP archive before deleting the unzipped result directory. |

## Configuration

`main.py` reads `datasets.config` from the project directory. It contains a
Python-literal list of dictionaries. Every entry must define:

- `data_url`: a local CSV path or a downloadable dataset URL;
- `target_column`: the name of the column to predict;
- `output_directory`: the directory in which the dataset's results are written.

An optional `url` field can hold a dataset information page. Add or remove
entries to control which datasets are processed. Ensure that local CSV files
referenced by the configuration exist at the specified paths.

## Installation

Python 3.10 or newer is recommended.

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the project

Run from the project directory:

```bash
python main.py
```

For each configured dataset, the pipeline:

1. Loads and prepares the data, then creates a reproducible train/test split.
2. Evaluates the configured classifiers and regressors.
3. Saves classification, per-class, regression and comparison results as CSV.
4. Saves each classifier's confusion matrix as a CSV file.
5. Generates the full set of English visualizations.
6. Generates the visualizations once, using English labels and `_en.png` filenames.
7. Generates the English HTML report and embeds the English figures.
8. Generates the Dutch HTML report and embeds those exact same English figures; report text and tables remain Dutch.
9. Creates and verifies a ZIP archive, then removes the unzipped results directory.

## Visualizations shared by both reports

The workflow generates each PNG visualization only once, in English. Both
HTML reports embed these same English-labelled images directly as relative file paths data
URIs. The Dutch report keeps Dutch explanatory text, navigation, tables and
confusion-matrix tables, but does not generate a second set of Dutch PNGs.

| Visualization | Generated filename pattern | Used by |
|---|---|---|
| Classification comparison | `classification_comparison_en.png` | English and Dutch reports |
| Regression comparison | `regression_comparison_en.png` | English and Dutch reports |
| Actual versus predicted | `actual_vs_predicted_en.png` | English and Dutch reports |
| Confusion matrices | `confusion_matrix_<model>_en.png` | English and Dutch reports |
| Classification feature importance | `classification_feature_importance_en.png` | English and Dutch reports |
| Regression feature importance | `regression_feature_importance_en.png` | English and Dutch reports |

Figures that do not apply to a dataset or model are skipped. For example,
actual-versus-predicted figures require regression results, and feature
importance figures require a fitted estimator exposing `feature_importances_`.

## Reports

The output directory contains:

- `evaluation_report.html`: English report referencing shared English visualizations by relative filename.
- `evaluatierapport_nl.html`: Dutch report referencing the same English visualizations by relative filename.

Both reports include numerical evaluation results and confusion matrices.
The Dutch report contains each confusion matrix as a Dutch-labelled HTML table.
Both reports reference the same English PNG files. Keep the HTML reports and PNG
files together in the same output directory so the relative image links resolve.

## Evaluation methodology

The project uses the configured train/test split and cross-validation
strategies in `dataset.py`. Classification uses stratified folds where
appropriate; regression uses ordinary K-fold cross-validation. Scale-sensitive
estimators use pipelines so that preprocessing is fitted within each training
fold, helping prevent validation data leakage.

Classification metrics include accuracy, precision, recall and F1. Regression
metrics include MAE, RMSE and R². Both task types are also compared using MAE
and RMSE on the same held-out observations; regression predictions are not
rounded before these errors are calculated.
