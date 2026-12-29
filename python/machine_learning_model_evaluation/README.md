 <!-- Copyright (c) 2026 Freek van den Berg -->
(c) 2026 Freek van den Berg

# Machine Learning Model Evaluation: Classification and Regression

A configurable Python project for comparing supervised **classification** and **regression** algorithms on CSV datasets.

The project evaluates 19 classification algorithms and 13 regression algorithms using a reproducible train/test split and cross-validation. It saves numerical results, generates English visualizations, and produces English and Dutch HTML reports that share the same English PNG images.

The goal is to make it easy to compare different machine-learning algorithms on the same dataset, examine their predictive performance, and understand the differences between classification and regression.

## Features

- Multiple datasets configured through `datasets.config`.
- CSV loading with automatic separator detection.
- Automatic removal of rows containing missing values.
- Integer encoding of non-numeric target labels.
- Reproducible 80/20 train/test split.
- Five-fold stratified cross-validation for classification.
- Five-fold cross-validation for regression.
- 19 classification algorithms.
- 13 regression algorithms.
- Feature scaling using `StandardScaler` pipelines where appropriate.
- Classification metrics, per-class results and confusion matrices.
- Regression metrics, including MAE, RMSE and R².
- Cross-validation scores and execution-time measurements.
- CSV files containing evaluation results.
- English PNG visualizations generated only once.
- English and Dutch HTML reports using the same English images.
- Dutch explanatory text and Dutch confusion-matrix tables.
- Relative image paths (no Base64 embedding).
- ZIP archiving with integrity verification.
- Automatic removal of uncompressed results after successful archiving.

## Project structure

```text
machine_learning_model_evaluation/
├── main.py
├── datasets.config
├── datasets/
│   ├── glass.csv
│   └── Dry_Bean_Dataset.csv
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

The dataset files shown are examples from the current configuration. Your local installation may contain additional datasets.

### Module responsibilities

| Module | Responsibility |
|---|---|
| `main.py` | Coordinates data loading, model creation, evaluation, reports, visualizations and archiving. |
| `datasets.config` | Defines the CSV source, target column and output directory for each dataset. |
| `dataset.py` | Loads, inspects, prepares and splits datasets. |
| `models.py` | Defines the classification and regression estimators. |
| `evaluation.py` | Trains models, performs cross-validation and calculates evaluation metrics. |
| `results_saver.py` | Saves evaluation results and confusion matrices as CSV files. |
| `visualization.py` | Generates English PNG visualizations. |
| `visualization_nl.py` | Legacy Dutch visualization module; it is not called by the current main workflow. |
| `html_report_generator.py` | Generates the English HTML report. |
| `html_report_generator_nl.py` | Generates the Dutch HTML report using the same English PNG images. |
| `results_archiver.py` | Creates and verifies ZIP archives before deleting uncompressed results. |

---

## Classification methods

The `Models.get_classifiers()` method in `models.py` defines 19 classification algorithms.

| # | Classification method | Scikit-learn estimator |
|---:|---|---|
| 1 | Logistic Regression | `LogisticRegression` |
| 2 | Ridge Classifier | `RidgeClassifier` |
| 3 | SGD Classifier | `SGDClassifier` |
| 4 | Decision Tree | `DecisionTreeClassifier` |
| 5 | Extra Tree | `ExtraTreeClassifier` |
| 6 | Random Forest | `RandomForestClassifier` |
| 7 | Extra Trees | `ExtraTreesClassifier` |
| 8 | Gradient Boosting | `GradientBoostingClassifier` |
| 9 | AdaBoost | `AdaBoostClassifier` |
| 10 | Histogram Gradient Boosting | `HistGradientBoostingClassifier` |
| 11 | Linear SVM | `LinearSVC` |
| 12 | SVM Linear Kernel | `SVC(kernel="linear")` |
| 13 | SVM RBF Kernel | `SVC(kernel="rbf")` |
| 14 | SVM Polynomial Kernel | `SVC(kernel="poly")` |
| 15 | K Nearest Neighbours | `KNeighborsClassifier` |
| 16 | Radius Neighbours | `RadiusNeighborsClassifier` |
| 17 | Gaussian Naive Bayes | `GaussianNB` |
| 18 | Linear Discriminant Analysis | `LinearDiscriminantAnalysis` |
| 19 | Multi-Layer Perceptron | `MLPClassifier` |

### Classification algorithm families

The classification algorithms represent several different approaches:

**Linear models**

- Logistic Regression
- Ridge Classifier
- SGD Classifier

These models learn linear decision boundaries to separate observations into classes.

**Tree-based models**

- Decision Tree
- Extra Tree

These models use feature-based decision rules to divide the feature space into regions associated with different classes.

**Ensemble methods**

- Random Forest
- Extra Trees
- Gradient Boosting
- AdaBoost
- Histogram Gradient Boosting

Ensemble algorithms combine multiple estimators to improve predictive performance and robustness.

**Support Vector Machines**

- Linear SVM
- SVM Linear Kernel
- SVM RBF Kernel
- SVM Polynomial Kernel

Support Vector Machines construct decision boundaries. Kernel functions allow them to model different types of decision boundaries.

**Neighbour-based methods**

- K Nearest Neighbours
- Radius Neighbours

These methods classify observations based on nearby training examples.

**Probabilistic methods**

- Gaussian Naive Bayes

This algorithm uses Bayes' theorem and probabilistic assumptions to estimate class membership.

**Discriminant analysis**

- Linear Discriminant Analysis

This method models class separation using statistical distributions.

**Neural networks**

- Multi-Layer Perceptron

A neural network that learns non-linear relationships between input features and class labels.

---

## Regression methods

The `Models.get_regressors()` method in `models.py` defines 13 regression algorithms.

| # | Regression method | Scikit-learn estimator |
|---:|---|---|
| 1 | Dummy Regression | `DummyRegressor` |
| 2 | Linear Regression | `LinearRegression` |
| 3 | Ridge Regression | `Ridge` |
| 4 | Lasso Regression | `Lasso` |
| 5 | Elastic Net | `ElasticNet` |
| 6 | Decision Tree Regression | `DecisionTreeRegressor` |
| 7 | Random Forest Regression | `RandomForestRegressor` |
| 8 | Extra Trees Regression | `ExtraTreesRegressor` |
| 9 | Gradient Boosting Regression | `GradientBoostingRegressor` |
| 10 | Histogram Gradient Boosting Regression | `HistGradientBoostingRegressor` |
| 11 | K Nearest Neighbours Regression | `KNeighborsRegressor` |
| 12 | Support Vector Regression | `SVR` |
| 13 | Multi-Layer Perceptron Regression | `MLPRegressor` |

### Regression algorithm families

**Baseline regression**

- Dummy Regression

Provides a baseline by predicting the mean of the training target values.

**Linear models**

- Linear Regression
- Ridge Regression
- Lasso Regression
- Elastic Net

These models estimate relationships between input features and a continuous target.

**Tree-based models**

- Decision Tree Regression

Uses feature-based decision rules to predict numerical values.

**Ensemble methods**

- Random Forest Regression
- Extra Trees Regression
- Gradient Boosting Regression
- Histogram Gradient Boosting Regression

These methods combine multiple decision trees to improve predictive performance.

**Neighbour-based regression**

- K Nearest Neighbours Regression

Predicts numerical values using nearby training observations.

**Support Vector Regression**

- Support Vector Regression

Uses support vector methods to model continuous outputs. The current implementation uses an RBF kernel.

**Neural networks**

- Multi-Layer Perceptron Regression

Uses a neural network to learn potentially complex non-linear relationships between features and numerical target values.

---

## Configuration

The project reads `datasets.config` from the project directory.

The file contains a Python-literal list of dictionaries. Each dataset entry must contain:

| Field | Required | Description |
|---|---|---|
| `data_url` | Yes | Path to a local CSV file or URL of a downloadable CSV file. |
| `target_column` | Yes | Name of the column to predict. |
| `output_directory` | Yes | Dataset-specific output directory. |
| `url` | No | Optional information page for the dataset. |

### Example configuration

```python
[
    {
        "data_url": "datasets/glass.csv",
        "target_column": "Type",
        "output_directory": "glass_results",
        "url": "https://www.kaggle.com/datasets/uciml/glass"
    },
    {
        "data_url": "datasets/Dry_Bean_Dataset.csv",
        "target_column": "Class",
        "output_directory": "dry_bean_results",
        "url": "https://archive.ics.uci.edu/dataset/602/dry+bean+dataset"
    },
    {
        "data_url": (
            "https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "wine-quality/winequality-red.csv"
        ),
        "target_column": "quality",
        "output_directory": "wine_quality_results",
        "url": "https://archive.ics.uci.edu/dataset/186/wine+quality"
    }
]
```

Add or remove entries to control which datasets are processed. Ensure that local CSV files exist at their configured paths.

### Target preparation

The target column is separated from the input features.

The current implementation:

1. Removes rows containing missing values.
2. Converts numeric target values to integers.
3. Sorts non-numeric target labels.
4. Encodes non-numeric labels as integer values starting at zero.
5. Retains the mapping between original target labels and encoded values in `target_class_mapping`.

For example, categorical labels can be encoded as follows:

| Original class | Encoded value |
|---|---:|
| BARBUNYA | 0 |
| BOMBAY | 1 |
| CALI | 2 |
| DERMASON | 3 |
| HOROZ | 4 |
| SEKER | 5 |
| SIRA | 6 |

The same encoded target can then be used for classification and regression experiments.

**Important:** Regression errors for integer-encoded categorical targets measure distances between encoded numbers, not meaningful distances between the original category names. Numeric target values are also cast to integers by the current implementation, so the project is intended for integer-valued targets.

---

## Installation

Python 3.10 or newer is recommended.

Clone the repository:

```bash
git clone https://github.com/fatvdbergdotus/ai.git
cd ai/python/machine_learning_model_evaluation
```

Create a virtual environment:

```bash
python -m venv .venv
```

### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

### macOS/Linux

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Dependencies

The current `requirements.txt` specifies:

| Package | Minimum version |
|---|---|
| NumPy | 1.24 |
| Pandas | 2.0 |
| Scikit-learn | 1.3 |
| Matplotlib | 3.7 |

---

## Running the project

Run the pipeline from the project directory:

```bash
python main.py
```

For each configured dataset, the pipeline performs the following steps:

1. Loads the dataset and inspects its structure.
2. Removes incomplete rows and prepares the input features and target.
3. Encodes non-numeric target labels.
4. Creates a reproducible train/test split.
5. Creates the classification and regression model collections.
6. Evaluates all classifiers using five-fold stratified cross-validation.
7. Evaluates all regressors using five-fold cross-validation.
8. Fits the models on the complete training partition.
9. Evaluates predictions on the held-out test partition.
10. Saves numerical results and confusion matrices as CSV files.
11. Generates English PNG visualizations once.
12. Generates the English HTML report.
13. Generates the Dutch HTML report using the same English PNG images.
14. Creates and verifies a ZIP archive of the results.
15. Removes the uncompressed result directory after successful archive verification.

The main workflow processes each configured dataset in turn.

The output directory is defined by `OUTPUT_SUBDIRECTORY` in `main.py`, currently:

```python
OUTPUT_SUBDIRECTORY = "output/"
```

---

## Evaluation methodology

### Data splitting and cross-validation

The current workflow uses:

| Parameter | Value |
|---|---|
| Training data | 80% |
| Test data | 20% |
| Random state | 42 |
| Classification folds | 5 |
| Regression folds | 5 |

Classification uses `StratifiedKFold`, which aims to preserve class proportions across folds.

Regression uses `KFold`.

Both cross-validation strategies use shuffling and the configured random state.

Cross-validation is performed on the training partition only. Afterwards, a fresh estimator is fitted on the complete training partition and evaluated on the held-out test partition.

### Feature scaling and leakage prevention

Estimators that are sensitive to feature scales are wrapped in a scikit-learn `Pipeline` containing `StandardScaler`.

Standardization transforms a feature using:

```text
z = (x - mean_training) / standard_deviation_training
```

The scaler is fitted separately within each cross-validation training fold. This prevents information from the validation fold from being used when calculating scaling parameters.

Tree-based estimators are generally used without standard scaling.

### Classification metrics

The project calculates the following classification metrics:

| Metric | Description | Preferred direction |
|---|---|---|
| Accuracy | Fraction of predictions that exactly match the actual class. | Higher |
| Precision | Proportion of positive predictions that are correct, averaged using class support. | Higher |
| Recall | Proportion of actual class members correctly identified, averaged using class support. | Higher |
| F1 Weighted | Support-weighted average of class-level F1 scores. | Higher |
| F1 Macro | Unweighted average of class-level F1 scores. | Higher |
| MAE | Mean absolute difference between actual and predicted integer class codes. | Lower |
| RMSE | Root mean squared difference between actual and predicted integer class codes. | Lower |

Cross-validation accuracy and weighted F1 means and standard deviations are also recorded.

The project additionally generates per-class precision, recall, F1-score and support.

#### Confusion matrices

A confusion matrix summarizes the classification results:

- Rows represent actual classes.
- Columns represent predicted classes.
- Diagonal cells represent correct classifications.
- Off-diagonal cells represent incorrect classifications.

Confusion matrices are saved as CSV files and English PNG visualizations.

### Regression metrics

The project calculates the following regression metrics:

| Metric | Description | Preferred direction |
|---|---|---|
| MAE | Mean Absolute Error. | Lower |
| RMSE | Root Mean Squared Error. | Lower |
| R² | Coefficient of determination. | Higher |

The formulas are:

**Mean Absolute Error**

\[
MAE = \frac{1}{N}\sum_{i=1}^{N}|y_i-\hat{y}_i|
\]

**Root Mean Squared Error**

\[
RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2}
\]

**Coefficient of determination**

\[
R^2 = 1-\frac{\sum_i(y_i-\hat{y}_i)^2}{\sum_i(y_i-\bar{y})^2}
\]

Where:

- \(y_i\) is the actual target value.
- \(\hat{y}_i\) is the predicted target value.
- \(\bar{y}\) is the mean actual target value.
- \(N\) is the number of observations.

Regression predictions are not rounded before calculating MAE and RMSE.

An R² value of 1 represents perfect predictions. A value of 0 corresponds to the mean-prediction baseline, while a negative value means that the model performs worse than that baseline on the evaluated data.

Cross-validation means and standard deviations are also recorded for MAE, RMSE and R².

### Execution-time measurements

For each model, the evaluation records:

- Total wall-clock time for cross-validation.
- Mean fit time per cross-validation fold.
- Mean scoring time per cross-validation fold.
- Final model fitting time.
- Test-set prediction time.
- Total measured execution time.

The total is calculated as:

```text
Total Execution Time =
    CV Execution Time
    + Fit Execution Time
    + Predict Execution Time
```

Execution times depend on hardware, parallelism, software versions, dataset size and estimator configuration. They should be interpreted as measurements from a particular run.

### Classification versus regression

The project compares both task formulations using MAE and RMSE calculated on the same held-out observations.

Classification predictions are discrete integer labels. Regression predictions are continuous numerical values.

When target values have a meaningful numerical order, this comparison provides insight into the numerical distance between predicted and actual values.

For categorical targets encoded as integers, however, distances between class codes are arbitrary. MAE and RMSE should therefore be interpreted cautiously.

The combined numerical comparison should always be considered alongside classification metrics, per-class results and confusion matrices.

---

## Results and output files

The project generates a separate results directory for each configured dataset.

For example:

```text
output/
├── glass_results.zip
├── dry_bean_results.zip
└── wine_quality_results.zip
```

Before archiving, the dataset-specific results directory contains files such as:

| File | Description |
|---|---|
| `classifier_results.csv` | Classification metrics and cross-validation results. |
| `class_results.csv` | Per-class precision, recall, F1-score and support. |
| `regression_results.csv` | Regression metrics and cross-validation results. |
| `classification_vs_regression.csv` | Combined numerical and execution-time comparison. |
| `confusion_matrix_<model>.csv` | Confusion matrix for an individual classifier. |
| `classification_comparison_en.png` | Weighted-F1 comparison of classifiers. |
| `regression_comparison_en.png` | MAE and RMSE comparison of regressors. |
| `actual_vs_predicted_en.png` | Actual versus predicted values for the regression model with the lowest test MAE. |
| `confusion_matrix_<model>_en.png` | English confusion-matrix visualization. |
| `classification_feature_importance_en.png` | Random Forest classification feature importance, when available. |
| `regression_feature_importance_en.png` | Random Forest regression feature importance, when available. |
| `evaluation_report.html` | English HTML report. |
| `evaluatierapport_nl.html` | Dutch HTML report. |

Some figures are generated only when relevant results are available. For example, actual-versus-predicted figures require regression results. Feature-importance figures require fitted estimators exposing `feature_importances_`.

---

## Visualizations shared by both reports

The current `main.py` workflow calls `visualization.py` once.

It generates English-labelled PNG images using the `_en.png` suffix.

Both HTML reports reference these **same English PNG files**.

- No Dutch PNG images are generated by the current main workflow.
- No Base64 image embedding is used.
- Both reports use ordinary relative image paths.
- The images are stored alongside the HTML reports.

The following files must remain together:

```text
results/
├── evaluation_report.html
├── evaluatierapport_nl.html
├── classification_comparison_en.png
├── regression_comparison_en.png
├── actual_vs_predicted_en.png
├── classification_feature_importance_en.png
├── regression_feature_importance_en.png
└── confusion_matrix_*_en.png
```

The HTML files will not display their figures when separated from the corresponding PNG files.

When sharing reports, distribute the complete results directory or the ZIP archive rather than individual HTML files.

## HTML reports

### English report

`evaluation_report.html`

The English report contains:

- Experiment overview.
- Dataset information.
- Classification results.
- Regression results.
- Classification-versus-regression comparison.
- Execution-time measurements.
- Per-class classification results.
- Confusion matrices.
- Actual-versus-predicted values.
- English visualizations.
- Detailed explanations of metrics and figures.

### Dutch report

`evaluatierapport_nl.html`

The Dutch report contains the corresponding Dutch-language explanations, navigation, result tables and confusion-matrix tables.

It references the same English PNG files as the English report. The plots themselves retain their English labels.

---

## ZIP archiving

After generating reports, visualizations and CSV files, the application creates a ZIP archive for each dataset.

The archiver:

1. Creates a temporary ZIP file.
2. Adds all files from the dataset results directory while preserving their relative paths.
3. Reopens the archive and verifies its integrity.
4. Replaces the final archive only after verification succeeds.
5. Removes the uncompressed results directory only after the archive has been successfully verified.

If archive creation or verification fails, the uncompressed results directory is retained.

This prevents the project from deleting the only copy of the experiment results when a valid archive has not been produced.

---

## Customization

### Adding a dataset

1. Place the CSV file in the project directory or provide a downloadable CSV URL.
2. Add a configuration entry to `datasets.config`.
3. Set `target_column` to the exact target column name.
4. Choose a distinct `output_directory`.
5. Run `python main.py`.

### Changing the train/test split

The `Dataset` instance is created in `main.py`.

The current settings are:

```python
test_size=0.20
random_state=42
cv_splits=5
```

Adjust these values to change the experiment.

### Adding or modifying models

Add estimators to either:

```python
Models.get_classifiers()
```

or:

```python
Models.get_regressors()
```

in `models.py`.

For models sensitive to feature scales, use a scikit-learn `Pipeline` containing `StandardScaler`. Use the configured random state for stochastic estimators where applicable.

---

## Limitations and interpretation

- The project compares configured estimators; it does not automatically perform hyperparameter optimization.
- Results depend on the dataset, data preparation, train/test split, random seed, estimator settings, software versions and hardware.
- A single held-out test partition is not a substitute for evaluation on independent external data.
- Numeric error metrics on integer-encoded categorical targets may not express meaningful distances between categories.
- Feature importance is an estimator-specific measure and does not establish causality.
- Execution times are measurements from a particular run and machine, not universal speed guarantees.
- The current implementation casts numeric targets to integers. Continuous decimal targets should be checked before using the workflow.

## References

- [Scikit-learn documentation](https://scikit-learn.org/stable/)
- [NumPy documentation](https://numpy.org/doc/)
- [Pandas documentation](https://pandas.pydata.org/docs/)
- [Matplotlib documentation](https://matplotlib.org/stable/)
- [Glass Identification dataset](https://www.kaggle.com/datasets/uciml/glass)
- [Dry Bean dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
- [Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality)

## License and copyright

Copyright (c) 2026 Freek van den Berg. All rights reserved.
