# Copyright (c) 2026 Freek van den Berg
from pathlib import Path
import pandas as pd


class ResultsSaver:
    """Persist evaluation tables and confusion matrices as CSV files."""

    def __init__(self, output_dir="wine_quality_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _save_dataframe(self, data, filename, index=False):
        dataframe = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        path = self.output_dir / filename
        dataframe.to_csv(path, index=index)
        print(f"Saved: {path}")
        return path

    def save_classification_results(self, results):
        return self._save_dataframe(results, "classifier_results.csv")

    def save_class_results(self, results):
        return self._save_dataframe(results, "class_results.csv")

    def save_regression_results(self, results):
        return self._save_dataframe(results, "regression_results.csv")

    def save_comparison_results(self, results):
        return self._save_dataframe(results, "classification_vs_regression.csv")

    def save_confusion_matrix(self, matrix, labels, model_name):
        dataframe = pd.DataFrame(matrix, index=labels, columns=labels)
        filename = f"confusion_matrix_{self._safe_name(model_name)}.csv"
        return self._save_dataframe(dataframe, filename, index=True)

    def save_all(self, evaluation):
        self.save_classification_results(evaluation.classification_results)
        self.save_class_results(evaluation.class_results)
        self.save_regression_results(evaluation.regression_results)
        comparison = evaluation.compare_classification_and_regression()
        self.save_comparison_results(comparison)

        for name, matrix in evaluation.confusion_matrices.items():
            self.save_confusion_matrix(
                matrix, evaluation.dataset.quality_labels, name
            )

        return comparison

    @staticmethod
    def _safe_name(name):
        return (
            name.lower().replace(" ", "_")
            .replace("/", "_").replace("-", "_")
        )
