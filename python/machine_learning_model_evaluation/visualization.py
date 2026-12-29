# Copyright (c) 2026 Freek van den Berg
"""Generate the complete set of model visualizations in English or Dutch."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class Visualization:
    """Create language-specific PNG figures from fitted models and results."""

    def __init__(self, dataset, evaluation, output_dir="results", language="en"):
        if language not in {"en", "nl"}:
            raise ValueError("language must be 'en' or 'nl'")
        self.dataset = dataset
        self.evaluation = evaluation
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.language = language
        self.target_name = str(getattr(dataset, "target_column", "target"))

    def _filename(self, stem):
        return self.output_dir / f"{stem}_{self.language}.png"

    def _text(self, english, dutch):
        return dutch if self.language == "nl" else english

    def generate_all(self):
        """Generate all applicable figures for this language."""
        self.plot_classification_comparison()
        self.plot_regression_comparison()
        self.plot_actual_vs_predicted()
        self.plot_confusion_matrices()
        self.plot_feature_importance("Random Forest", "classification")
        self.plot_feature_importance("Random Forest Regression", "regression")

    def plot_classification_comparison(self):
        results = pd.DataFrame(self.evaluation.classification_results)
        if results.empty:
            return
        results = results.sort_values("F1 Weighted", ascending=True)
        ax = results.plot(
            x="Model", y="F1 Weighted", kind="barh",
            figsize=(11, max(6, len(results) * 0.32)), legend=False
        )
        ax.set_title(self._text(
            "Classification models - weighted F1",
            "Classificatiemodellen - gewogen F1-score"
        ))
        ax.set_xlabel(self._text("Weighted F1", "Gewogen F1-score"))
        ax.set_ylabel("")
        plt.tight_layout()
        plt.savefig(self._filename("classification_comparison"), dpi=150)
        plt.close()

    def plot_regression_comparison(self):
        results = pd.DataFrame(self.evaluation.regression_results)
        if results.empty:
            return
        results = results.sort_values("MAE", ascending=False)
        ax = results.plot(
            x="Model", y=["MAE", "RMSE"], kind="barh",
            figsize=(11, max(6, len(results) * 0.38))
        )
        ax.set_title(self._text(
            "Regression models - test error",
            "Regressiemodellen - testfout"
        ))
        ax.set_xlabel(self._text("Error (target units)", "Fout (eenheden van de doelvariabele)"))
        ax.set_ylabel("")
        plt.tight_layout()
        plt.savefig(self._filename("regression_comparison"), dpi=150)
        plt.close()

    def plot_actual_vs_predicted(self):
        if not self.evaluation.regression_results:
            return
        y_true = self.dataset.y_test.to_numpy()
        best_name = min(
            self.evaluation.regression_results, key=lambda row: row["MAE"]
        )["Model"]
        if best_name not in self.evaluation.predictions:
            return
        predicted = self.evaluation.predictions[best_name]

        plt.figure(figsize=(7, 6))
        plt.scatter(y_true, predicted, alpha=0.65)
        lower = min(float(np.min(y_true)), float(np.min(predicted)))
        upper = max(float(np.max(y_true)), float(np.max(predicted)))
        plt.plot([lower, upper], [lower, upper], linestyle="--")
        plt.xlabel(self._text(
            f"Actual {self.target_name}", f"Werkelijke waarde van {self.target_name}"
        ))
        plt.ylabel(self._text(
            f"Predicted {self.target_name}", f"Voorspelde waarde van {self.target_name}"
        ))
        plt.title(self._text(
            f"Actual vs predicted - {best_name}",
            f"Werkelijk versus voorspeld - {best_name}"
        ))
        plt.tight_layout()
        plt.savefig(self._filename("actual_vs_predicted"), dpi=150)
        plt.close()

    def plot_confusion_matrices(self):
        labels = list(getattr(
            self.dataset, "class_labels",
            getattr(self.dataset, "quality_labels", [])
        ))
        for name, matrix in self.evaluation.confusion_matrices.items():
            fig, ax = plt.subplots(figsize=(6, 5))
            image = ax.imshow(matrix)
            ax.set_title(self._text(
                f"Confusion matrix - {name}", f"Confusiematrix - {name}"
            ))
            ax.set_xlabel(self._text(
                f"Predicted {self.target_name}", f"Voorspelde {self.target_name}"
            ))
            ax.set_ylabel(self._text(
                f"Actual {self.target_name}", f"Werkelijke {self.target_name}"
            ))
            ax.set_xticks(range(len(labels)), labels=labels)
            ax.set_yticks(range(len(labels)), labels=labels)
            fig.colorbar(image, ax=ax, label=self._text("Count", "Aantal"))
            threshold = float(np.max(matrix)) / 2 if np.size(matrix) else 0
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(
                        j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > threshold else "black"
                    )
            fig.tight_layout()
            fig.savefig(
                self._filename(f"confusion_matrix_{self._safe_name(name)}"),
                dpi=140
            )
            plt.close(fig)

    def plot_feature_importance(self, model_name, model_type, top_n=11):
        model = self.evaluation.fitted_models.get(model_name)
        if model is None:
            print(self._text(
                f"Skipping feature importance: {model_name} was not fitted.",
                f"Kenmerkbelangrijkheid overgeslagen: {model_name} is niet getraind."
            ))
            return

        estimator = model
        if hasattr(model, "named_steps"):
            estimator = model.named_steps.get("model", model)
        if not hasattr(estimator, "feature_importances_"):
            print(self._text(
                f"Skipping feature importance: {model_name} has no feature_importances_.",
                f"Kenmerkbelangrijkheid overgeslagen: {model_name} heeft geen feature_importances_."
            ))
            return

        importance = pd.Series(
            estimator.feature_importances_,
            index=self.dataset.feature_names
        ).sort_values(ascending=True).tail(top_n)
        ax = importance.plot(
            kind="barh", figsize=(9, max(5, len(importance) * 0.4)),
            title=self._text(
                f"{model_name} - feature importance",
                f"{model_name} - kenmerkbelangrijkheid"
            )
        )
        ax.set_xlabel(self._text("Importance", "Belangrijkheid"))
        ax.set_ylabel(self._text("Feature", "Kenmerk"))
        plt.tight_layout()
        plt.savefig(self._filename(f"{model_type}_feature_importance"), dpi=150)
        plt.close()

    @staticmethod
    def _safe_name(name):
        return (
            str(name).lower().replace(" ", "_").replace("/", "_")
            .replace("-", "_")
        )
