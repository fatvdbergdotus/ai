# Copyright (c) 2026 Freek van den Berg
import time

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
    """Fit models and collect predictive metrics and execution times."""

    def __init__(self, dataset, n_jobs=-1):
        self.dataset = dataset
        self.n_jobs = n_jobs

        self.classification_results = []
        self.regression_results = []
        self.class_results = []
        self.confusion_matrices = {}
        self.predictions = {}
        self.fitted_models = {}

    @staticmethod
    def _timing_metrics(cv, cv_execution_time, fit_execution_time,
                        predict_execution_time):
        """Return comparable timing measurements for one model."""
        return {
            "CV Execution Time (s)": cv_execution_time,
            "CV Mean Fit Time (s)": cv["fit_time"].mean(),
            "CV Mean Score Time (s)": cv["score_time"].mean(),
            "Fit Execution Time (s)": fit_execution_time,
            "Predict Execution Time (s)": predict_execution_time,
            "Total Execution Time (s)": (
                cv_execution_time + fit_execution_time + predict_execution_time
            ),
        }

    def evaluate_classifiers(self, classifiers):
        X_train, X_test = self.dataset.X_train, self.dataset.X_test
        y_train, y_test = self.dataset.y_train, self.dataset.y_test

        for name, estimator in classifiers.items():
            print(f"Evaluating classifier: {name}")
            model = clone(estimator)

            cv_start = time.perf_counter()
            cv = cross_validate(
                model, X_train, y_train,
                cv=self.dataset.classification_cv,
                scoring={"accuracy": "accuracy", "f1_weighted": "f1_weighted"},
                n_jobs=self.n_jobs,
                error_score="raise",
            )
            cv_execution_time = time.perf_counter() - cv_start

            fit_start = time.perf_counter()
            model.fit(X_train, y_train)
            fit_execution_time = time.perf_counter() - fit_start

            predict_start = time.perf_counter()
            predicted = model.predict(X_test)
            predict_execution_time = time.perf_counter() - predict_start

            result = {
                "Model": name,
                "Accuracy": accuracy_score(y_test, predicted),
                "Precision": precision_score(
                    y_test, predicted, average="weighted", zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predicted, average="weighted", zero_division=0
                ),
                "F1 Weighted": f1_score(
                    y_test, predicted, average="weighted", zero_division=0
                ),
                "F1 Macro": f1_score(
                    y_test, predicted, average="macro", zero_division=0
                ),
                "CV Accuracy Mean": cv["test_accuracy"].mean(),
                "CV Accuracy Std": cv["test_accuracy"].std(),
                "CV F1 Weighted Mean": cv["test_f1_weighted"].mean(),
                "CV F1 Weighted Std": cv["test_f1_weighted"].std(),
                # Treat class labels as ordered quality scores for comparison.
                "MAE": mean_absolute_error(y_test, predicted),
                "RMSE": np.sqrt(mean_squared_error(y_test, predicted)),
                **self._timing_metrics(
                    cv, cv_execution_time, fit_execution_time,
                    predict_execution_time
                ),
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

            cv_start = time.perf_counter()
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
            cv_execution_time = time.perf_counter() - cv_start

            fit_start = time.perf_counter()
            model.fit(X_train, y_train)
            fit_execution_time = time.perf_counter() - fit_start

            predict_start = time.perf_counter()
            predicted = model.predict(X_test)
            predict_execution_time = time.perf_counter() - predict_start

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
                **self._timing_metrics(
                    cv, cv_execution_time, fit_execution_time,
                    predict_execution_time
                ),
            }
            self.regression_results.append(result)
            self.predictions[name] = np.asarray(predicted)
            self.fitted_models[name] = model

        return pd.DataFrame(self.regression_results)

    def compare_classification_and_regression(self):
        classification = pd.DataFrame(self.classification_results)
        regression = pd.DataFrame(self.regression_results)

        timing_columns = [
            "CV Execution Time (s)",
            "CV Mean Fit Time (s)",
            "CV Mean Score Time (s)",
            "Fit Execution Time (s)",
            "Predict Execution Time (s)",
            "Total Execution Time (s)",
        ]
        result_columns = ["Model", "MAE", "RMSE", "Type", *timing_columns]

        if classification.empty and regression.empty:
            return pd.DataFrame(columns=result_columns)

        frames = []

        if not classification.empty:
            classifier_results = classification[
                ["Model", "MAE", "RMSE", *timing_columns]
            ].copy()
            classifier_results["Type"] = "Classification"
            frames.append(classifier_results)

        if not regression.empty:
            regressor_results = regression[
                ["Model", "MAE", "RMSE", *timing_columns]
            ].copy()
            regressor_results["Type"] = "Regression"
            frames.append(regressor_results)

        return pd.concat(frames, ignore_index=True).sort_values(
            "MAE"
        ).reset_index(drop=True)
