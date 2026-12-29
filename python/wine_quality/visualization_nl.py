# Copyright (c) 2026 Freek van den Berg
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class Visualization:
    """Create PNG figures from the fitted models and evaluation results."""

    def __init__(self, dataset, evaluation, output_dir="wine_quality_results"):
        self.dataset = dataset
        self.evaluation = evaluation
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_all(self):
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
        ax.set_title("Classificatiemodellen - gewogen F1-score")
        ax.set_xlabel("Gewogen F1-score")
        ax.set_ylabel("")
        plt.tight_layout()
        plt.savefig(self.output_dir / "classification_comparison.png", dpi=150)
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
        ax.set_title("Regressiemodellen - testfout")
        ax.set_xlabel("Fout (kwaliteitspunten)")
        ax.set_ylabel("")
        plt.tight_layout()
        plt.savefig(self.output_dir / "regression_comparison.png", dpi=150)
        plt.close()

    def plot_actual_vs_predicted(self):
        y_true = self.dataset.y_test.to_numpy()
        regression_names = [
            name for name in self.evaluation.predictions
            if name in {row["Model"] for row in self.evaluation.regression_results}
        ]
        if not regression_names:
            return

        # Plot the best regression model by held-out MAE.
        best_name = min(
            self.evaluation.regression_results, key=lambda row: row["MAE"]
        )["Model"]
        predicted = self.evaluation.predictions[best_name]

        plt.figure(figsize=(7, 6))
        plt.scatter(y_true, predicted, alpha=0.65)
        lower = min(float(np.min(y_true)), float(np.min(predicted)))
        upper = max(float(np.max(y_true)), float(np.max(predicted)))
        plt.plot([lower, upper], [lower, upper], linestyle="--")
        plt.xlabel("Werkelijke wijnkwaliteit")
        plt.ylabel("Voorspelde wijnkwaliteit")
        plt.title(f"Werkelijk versus voorspeld - {best_name}")
        plt.tight_layout()
        plt.savefig(self.output_dir / "actual_vs_predicted.png", dpi=150)
        plt.close()

    def plot_confusion_matrices(self):
        labels = self.dataset.quality_labels
        for name, matrix in self.evaluation.confusion_matrices.items():
            fig, ax = plt.subplots(figsize=(6, 5))
            image = ax.imshow(matrix)
            ax.set_title(f"Confusiematrix - {name}")
            ax.set_xlabel("Voorspelde kwaliteit")
            ax.set_ylabel("Werkelijke kwaliteit")
            ax.set_xticks(range(len(labels)), labels=labels)
            ax.set_yticks(range(len(labels)), labels=labels)
            fig.colorbar(image, ax=ax)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
            fig.tight_layout()
            filename = f"confusion_matrix_{self._safe_name(name)}.png"
            fig.savefig(self.output_dir / filename, dpi=140)
            plt.close(fig)

    def plot_feature_importance(self, model_name, model_type, top_n=11):
        model = self.evaluation.fitted_models.get(model_name)
        if model is None:
            print(f"Skipping kenmerkbelangrijkheid: {model_name} was not fitted.")
            return

        estimator = model
        if hasattr(model, "named_steps"):
            estimator = model.named_steps.get("model", model)

        if not hasattr(estimator, "feature_importances_"):
            print(f"Skipping kenmerkbelangrijkheid: {model_name} has no feature_importances_.")
            return

        importance = pd.Series(
            estimator.feature_importances_,
            index=self.dataset.feature_names
        ).sort_values(ascending=True).tail(top_n)

        ax = importance.plot(
            kind="barh", figsize=(9, max(5, len(importance) * 0.4)),
            title=f"{model_name} - kenmerkbelangrijkheid"
        )
        ax.set_xlabel("Belangrijkheid")
        ax.set_ylabel("Kenmerk")
        plt.tight_layout()
        filename = f"{model_type}_feature_importance.png"
        plt.savefig(self.output_dir / filename, dpi=150)
        plt.close()

    @staticmethod
    def _safe_name(name):
        return name.lower().replace(" ", "_").replace("/", "_").replace("-", "_")
