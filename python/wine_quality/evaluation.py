import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix
)


class Evaluation:
    """Fit models and collect classification and regression metrics."""

    def __init__(self, dataset, n_jobs=-1):
        self.dataset = dataset
        self.n_jobs = n_jobs

        self.classification_results = []
        self.regression_results = []
        self.class_results = []
        self.confusion_matrices = {}
        self.predictions = {}
        self.fitted_models = {}

    def evaluate_classifiers(self, classifiers):
        X_train, X_test = self.dataset.X_train, self.dataset.X_test
        y_train, y_test = self.dataset.y_train, self.dataset.y_test

        for name, estimator in classifiers.items():
            print(f"Evaluating classifier: {name}")
            model = clone(estimator)

            cv = cross_validate(
                model, X_train, y_train,
                cv=self.dataset.classification_cv,
                scoring={"accuracy": "accuracy", "f1_weighted": "f1_weighted"},
                n_jobs=self.n_jobs,
                error_score="raise",
            )

            model.fit(X_train, y_train)
            predicted = model.predict(X_test)

            result = {
                "Model": name,
                "Accuracy": accuracy_score(y_test, predicted),
                "Precision": precision_score(y_test, predicted, average="weighted", zero_division=0),
                "Recall": recall_score(y_test, predicted, average="weighted", zero_division=0),
                "F1 Weighted": f1_score(y_test, predicted, average="weighted", zero_division=0),
                "F1 Macro": f1_score(y_test, predicted, average="macro", zero_division=0),
                "CV Accuracy Mean": cv["test_accuracy"].mean(),
                "CV Accuracy Std": cv["test_accuracy"].std(),
                "CV F1 Weighted Mean": cv["test_f1_weighted"].mean(),
                "CV F1 Weighted Std": cv["test_f1_weighted"].std(),
                # Treat class labels as ordered quality scores for comparison.
                "MAE": mean_absolute_error(y_test, predicted),
                "RMSE": np.sqrt(mean_squared_error(y_test, predicted)),
            }
            self.classification_results.append(result)
            self.predictions[name] = np.asarray(predicted)
            self.fitted_models[name] = model

            report = classification_report(
                y_test, predicted, output_dict=True, zero_division=0
            )
            for label, metrics in report.items():
                if isinstance(metrics, dict):
                    self.class_results.append({
                        "Model": name, "Class": label, **metrics
                    })

            self.confusion_matrices[name] = confusion_matrix(
                y_test, predicted, labels=self.dataset.quality_labels
            )

        return pd.DataFrame(self.classification_results)

    def evaluate_regressors(self, regressors):
        X_train, X_test = self.dataset.X_train, self.dataset.X_test
        y_train, y_test = self.dataset.y_train, self.dataset.y_test

        for name, estimator in regressors.items():
            print(f"Evaluating regressor: {name}")
            model = clone(estimator)

            cv = cross_validate(
                model, X_train, y_train,
                cv=self.dataset.regression_cv,
                scoring={
                    "neg_mae": "neg_mean_absolute_error",
                    "neg_rmse": "neg_root_mean_squared_error",
                    "r2": "r2",
                },
                n_jobs=self.n_jobs,
                error_score="raise",
            )

            model.fit(X_train, y_train)
            predicted = model.predict(X_test)

            result = {
                "Model": name,
                "MAE": mean_absolute_error(y_test, predicted),
                "RMSE": np.sqrt(mean_squared_error(y_test, predicted)),
                "R2": r2_score(y_test, predicted),
                "CV MAE Mean": -cv["test_neg_mae"].mean(),
                "CV MAE Std": cv["test_neg_mae"].std(),
                "CV RMSE Mean": -cv["test_neg_rmse"].mean(),
                "CV RMSE Std": cv["test_neg_rmse"].std(),
                "CV R2 Mean": cv["test_r2"].mean(),
                "CV R2 Std": cv["test_r2"].std(),
            }
            self.regression_results.append(result)
            self.predictions[name] = np.asarray(predicted)
            self.fitted_models[name] = model

        return pd.DataFrame(self.regression_results)

    def compare_classification_and_regression(self):
        classification = pd.DataFrame(self.classification_results)
        regression = pd.DataFrame(self.regression_results)

        if classification.empty and regression.empty:
            return pd.DataFrame(columns=["Model", "MAE", "RMSE", "Type"])

        frames = []
        if not classification.empty:
            c = classification[["Model", "MAE", "RMSE"]].copy()
            c["Type"] = "Classification"
            frames.append(c)
        if not regression.empty:
            r = regression[["Model", "MAE", "RMSE"]].copy()
            r["Type"] = "Regression"
            frames.append(r)

        return pd.concat(frames, ignore_index=True).sort_values(
            "MAE"
        ).reset_index(drop=True)
