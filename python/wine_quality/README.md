<!-- Copyright (c) 2026 Freek van den Berg -->
# Wine Quality Prediction: Classification and Regression

A Python machine-learning project comparing classification and regression algorithms for predicting red wine quality from physicochemical measurements.

The project uses the **Red Wine Quality** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality). It produces CSV evaluation results, PNG visualizations and a self-contained HTML report with embedded figures and clickable navigation.

## Project goals

- Explore the relationship between wine measurements and quality scores.
- Compare classification and regression algorithms.
- Evaluate models using a consistent train/test split and cross-validation.
- Compare classification and regression errors using MAE and RMSE.
- Generate figures and a navigable HTML report.

## Dataset

This project uses the red-wine CSV file from UCI.

- Target: `quality`
- Input variables: 11 physicochemical features
- Observations: 1,599 in the original dataset
- Quality scores: integers from 3 through 8

The dataset is downloaded automatically on the first run, so an internet connection is required by default.

## Project structure

```text
wine_quality_project/
├── main.py
├── dataset.py
├── models.py
├── evaluation.py
├── results_saver.py
├── visualization.py
├── html_report_generator.py
├── requirements.txt
├── README.md
└── wine_quality_results/       # generated when the project runs
    ├── evaluation_report.html
    ├── classifier_results.csv
    ├── class_results.csv
    ├── regression_results.csv
    ├── classification_vs_regression.csv
    ├── confusion_matrix_*.csv
    └── *.png
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `main.py` | Reads dataset definitions from `datasets.config` and coordinates each experiment. |
| `datasets.config` | Lists the CSV/URL, target column and output directory for each dataset. |
| `results_archiver.py` | Creates and verifies a ZIP archive, then removes the unzipped results directory. |
| `dataset.py` | Loads, explores, prepares and splits the dataset. |
| `models.py` | Defines classification and regression estimators. |
| `evaluation.py` | Trains models and calculates evaluation metrics. |
| `results_saver.py` | Saves result tables and confusion matrices as CSV. |
| `visualization.py` | Generates PNG figures. |
| `html_report_generator.py` | Generates the standalone HTML report with embedded figures and anchor navigation. |

## Algorithms

### Classification (21 models)

1. Logistic Regression
2. Ridge Classifier
3. SGD Classifier
4. Passive Aggressive Classifier
5. Decision Tree
6. Extra Tree
7. Random Forest
8. Extra Trees
9. Gradient Boosting
10. AdaBoost
11. Histogram Gradient Boosting
12. Linear SVM
13. SVM with linear kernel
14. SVM with RBF kernel
15. SVM with polynomial kernel
16. K-Nearest Neighbours
17. Radius Neighbours
18. Gaussian Naive Bayes
19. Linear Discriminant Analysis
20. Quadratic Discriminant Analysis
21. Multi-Layer Perceptron

### Regression (13 models)

1. Dummy Regression
2. Linear Regression
3. Ridge Regression
4. Lasso Regression
5. Elastic Net
6. Decision Tree Regression
7. Random Forest Regression
8. Extra Trees Regression
9. Gradient Boosting Regression
10. Histogram Gradient Boosting Regression
11. K-Nearest Neighbours Regression
12. Support Vector Regression
13. Multi-Layer Perceptron Regression

## Installation

Python 3.10 or newer is recommended.

Create and activate a virtual environment.

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the project

Run from the project directory:

```bash
python main.py
```

The program will:

1. Read the configured dataset definitions from `datasets.config` and load each dataset (local CSV or URL).
2. Print basic dataset information and descriptive statistics.
3. Prepare the feature matrix and target vector.
4. Create a training and test partition.
5. Evaluate all classifiers and regressors.
6. Save evaluation results as CSV files.
7. Generate PNG figures.
8. Generate English and Dutch HTML reports, including the numeric confusion-matrix tables.
9. Create a ZIP archive for the results and delete the unzipped results directory only after archive verification succeeds.

Open `evaluation_report.html` in a web browser to inspect the results.

## Experimental methodology

### Train/test split

The dataset is split into:

- 80% training data
- 20% test data

The split uses `random_state=42` for reproducibility. Classification uses stratification to preserve the target-class distribution. The same partition is used for classification and regression so their test-set error metrics can be compared on the same observations.

### Cross-validation

Five-fold cross-validation is performed on the training partition only:

- `StratifiedKFold` for classification.
- `KFold` for regression.

The held-out test partition is not used during cross-validation.

### Feature scaling

Algorithms sensitive to feature scales are wrapped in a scikit-learn `Pipeline` containing `StandardScaler`. This ensures the scaler is fitted separately within each cross-validation training fold and helps prevent data leakage. Tree-based estimators are used without standard scaling.

## Evaluation metrics

### Classification

| Metric | Description |
|---|---|
| Accuracy | Fraction of predictions that match the true class. |
| Weighted precision | Precision averaged across classes, weighted by class support. |
| Weighted recall | Recall averaged across classes, weighted by class support. |
| Weighted F1 | Support-weighted F1 score. |
| Macro F1 | Unweighted mean of per-class F1 scores. |
| Confusion matrix | Counts of actual versus predicted classes. |

The report also includes per-class precision, recall, F1 and support, plus cross-validation accuracy and weighted F1 mean and standard deviation.

### Regression

| Metric | Description |
|---|---|
| MAE | Mean absolute prediction error. |
| RMSE | Root mean squared prediction error. |
| R² | Coefficient of determination. |

Cross-validation mean and standard deviation are also reported for MAE, RMSE and R².

### Comparing classification and regression

Both task types are evaluated using MAE and RMSE on the same held-out test observations. Classifiers predict discrete integer quality labels; regressors predict continuous quality scores.

**Regression predictions are not rounded before calculating MAE and RMSE.** This preserves the information in the regression output.

This is a useful numerical comparison, but classification and regression formulate the task differently. Wine quality is ordinal, and MAE/RMSE do not capture every aspect of that distinction.

## Generated output

| File | Contents |
|---|---|
| `classifier_results.csv` | Classification test and cross-validation metrics. |
| `class_results.csv` | Per-class classification metrics for each classifier. |
| `regression_results.csv` | Regression test and cross-validation metrics. |
| `classification_vs_regression.csv` | Combined MAE/RMSE comparison. |
| `confusion_matrix_*.csv` | Confusion matrix for each classifier. |
| `*.png` | Model comparisons, confusion matrices and other visualizations. |
| `evaluation_report.html` | Complete standalone HTML report. |

### HTML report

The HTML report contains:

- Classification results
- Regression results
- Classification-versus-regression comparison
- Per-class classification metrics
- Confusion matrices
- Actual and predicted values
- PNG figures embedded directly in the HTML
- Clickable navigation links to report sections and individual figures

Images are embedded as Base64 data, so the HTML report can be shared without separately copying the PNG files.

## Reproducibility

The project uses fixed random seeds for the train/test split, cross-validation folds and stochastic estimators where applicable.

For a record of the exact installed package versions, run:

```bash
pip freeze > environment.txt
```

## Limitations and possible extensions

This is an experimental model-comparison project, not a production wine-grading system.

Possible extensions include:

- Hyperparameter tuning with `GridSearchCV` or `RandomizedSearchCV`.
- Repeated cross-validation for more robust estimates.
- Ordinal classification methods that explicitly model the ordering of quality labels.
- Regression residual analysis and prediction intervals.
- Feature selection and permutation-based feature importance.
- Explainability methods such as SHAP.
- Evaluation on an independent external dataset.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- Matplotlib
- HTML and CSS

## Dataset attribution

Dataset source: [UCI Machine Learning Repository – Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality).

Refer to the UCI dataset page for dataset details and citation guidance. This is an independent educational project and is not affiliated with UCI.


## Dataset configuration

`main.py` reads `datasets.config` from the project directory. The file contains
a Python literal list of dictionaries. Each entry must define:

- `data_url`: a local CSV path or a downloadable dataset URL;
- `target_column`: the name of the column to predict;
- `output_directory`: the directory in which that dataset's results are written.

Add or remove dictionary entries to change the datasets processed by the run.
CSV separators are detected automatically, so comma- and semicolon-separated
files can be used in the same configuration.

After each dataset has been evaluated, `ResultsArchiver` creates
`<output_directory>.zip`, verifies the archive, and only then removes the
original results directory.
