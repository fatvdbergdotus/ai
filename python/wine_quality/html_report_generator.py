from pathlib import Path
import base64
import html
import re

import pandas as pd


class HTMLReportGenerator:
    """Generate a single, self-contained HTML report with navigation anchors."""

    TIMING_COLUMNS = [
        "CV Execution Time (s)",
        "CV Mean Fit Time (s)",
        "CV Mean Score Time (s)",
        "Fit Execution Time (s)",
        "Predict Execution Time (s)",
        "Total Execution Time (s)",
    ]

    def __init__(self, output_dir="wine_quality_results",
                 report_name="evaluation_report.html"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.report_path = self.output_dir / report_name

    def generate(self, evaluation, dataset):
        sections = []
        navigation = []

        classification = pd.DataFrame(evaluation.classification_results)
        regression = pd.DataFrame(evaluation.regression_results)

        self._add_table_section(
            sections, navigation, "Classification Results",
            "classification-results",
            self._without_timing_columns(classification),
            "Test-set metrics and cross-validation metrics."
        )
        self._add_table_section(
            sections, navigation, "Regression Results",
            "regression-results",
            self._without_timing_columns(regression),
            "Test-set metrics and cross-validation metrics."
        )

        comparison = evaluation.compare_classification_and_regression()
        comparison_columns = [
            column for column in ["Model", "MAE", "RMSE", "Type"]
            if column in comparison.columns
        ]
        self._add_table_section(
            sections, navigation, "Classification vs Regression",
            "model-comparison",
            comparison[comparison_columns],
            "MAE and RMSE are computed against the same held-out observations. "
            "Classification predictions are integer quality labels; regression "
            "predictions remain continuous."
        )

        self._add_execution_times(sections, navigation, evaluation)

        self._add_table_section(
            sections, navigation, "Per-Class Classification Results",
            "per-class-results",
            pd.DataFrame(evaluation.class_results)
        )
        self._add_confusion_matrices(sections, navigation, evaluation, dataset)

        prediction_data = pd.DataFrame({"Actual": dataset.y_test.to_numpy()})
        for name, predictions in evaluation.predictions.items():
            prediction_data[name] = predictions

        self._add_table_section(
            sections, navigation, "Actual vs Predicted Values",
            "predictions", prediction_data,
            "Predictions from all models on the same held-out test set."
        )
        self._add_figures(sections, navigation)

        document = self._create_document(navigation, sections, dataset)
        self.report_path.write_text(document, encoding="utf-8")
        print(f"HTML report generated: {self.report_path}")
        return self.report_path

    @classmethod
    def _without_timing_columns(cls, dataframe):
        """Remove timing fields from metric tables; they have a separate section."""
        if dataframe is None or dataframe.empty:
            return dataframe
        columns_to_drop = [
            column for column in cls.TIMING_COLUMNS
            if column in dataframe.columns
        ]
        return dataframe.drop(columns=columns_to_drop)

    def _add_execution_times(self, sections, navigation, evaluation):
        """Add one table containing timing results for all evaluated models."""
        anchor = "execution-times"
        navigation.append(self._link("Execution Times", anchor))

        rows = []
        timing_columns = [
            column for column in self.TIMING_COLUMNS
            if any(
                column in result
                for results in (
                    evaluation.classification_results,
                    evaluation.regression_results,
                )
                for result in results
            )
        ]

        for task_name, results in (
            ("Classification", evaluation.classification_results),
            ("Regression", evaluation.regression_results),
        ):
            for result in results:
                row = {
                    "Task": task_name,
                    "Model": result.get("Model", "Unknown"),
                }
                row.update({
                    column: result.get(column, float("nan"))
                    for column in timing_columns
                })
                rows.append(row)

        timing_dataframe = pd.DataFrame(
            rows, columns=["Task", "Model", *timing_columns]
        )
        content = [
            f'<section id="{anchor}">',
            "<h2>Execution Times</h2>",
            "<p>Execution times are measured in seconds. CV Execution Time is "
            "the wall-clock duration of the complete cross-validation operation. "
            "CV Mean Fit Time and CV Mean Score Time are average per-fold timings "
            "reported by scikit-learn. Total Execution Time is calculated as "
            "cross-validation wall-clock time plus the final full-training-set "
            "fit and test-set prediction.</p>",
        ]

        if timing_dataframe.empty or not timing_columns:
            content.append(
                "<p>No execution-time data found. Run the updated evaluation "
                "module to populate this table.</p>"
            )
        else:
            content.append(timing_dataframe.to_html(
                index=False, border=0, classes="results-table",
                float_format=lambda value: f"{value:.4f}",
                na_rep="—", escape=True
            ))

        content.append("</section>")
        sections.append("\n".join(content))

    def _add_table_section(self, sections, navigation, title, anchor,
                           dataframe, description=None):
        navigation.append(self._link(title, anchor))
        content = [f'<section id="{anchor}"><h2>{html.escape(title)}</h2>']
        if description:
            content.append(f"<p>{html.escape(description)}</p>")
        if dataframe is None or dataframe.empty:
            content.append("<p>No results available.</p>")
        else:
            content.append(dataframe.to_html(
                index=False, border=0, classes="results-table",
                float_format=lambda value: f"{value:.4f}", escape=True
            ))
        content.append("</section>")
        sections.append("\n".join(content))

    def _add_confusion_matrices(self, sections, navigation, evaluation, dataset):
        anchor = "confusion-matrices"
        navigation.append(self._link("Confusion Matrices", anchor))
        content = [
            f'<section id="{anchor}">',
            "<h2>Confusion Matrices</h2>",
            "<p>Rows represent actual quality labels; columns represent predictions.</p>"
        ]
        for name, matrix in evaluation.confusion_matrices.items():
            frame = pd.DataFrame(
                matrix, index=dataset.quality_labels,
                columns=dataset.quality_labels
            )
            content.append(f"<h3>{html.escape(name)}</h3>")
            content.append(frame.to_html(
                border=0, classes="results-table", escape=True
            ))
        content.append("</section>")
        sections.append("\n".join(content))

    def _add_figures(self, sections, navigation):
        figures = sorted(
            path for path in self.output_dir.glob("*.png")
            if path.is_file()
        )
        if not figures:
            return

        anchor = "figures"
        navigation.append(self._link("Figures", anchor))
        content = [
            f'<section id="{anchor}">',
            "<h2>Figures and Visualizations</h2>",
            "<p>All PNG figures found in the results directory are embedded below.</p>"
        ]

        for figure in figures:
            figure_id = "figure-" + self._slug(figure.stem)
            caption = figure.stem.replace("_", " ").title()
            encoded = self._encode_image(figure)
            content.append(f"""
                <figure id="{figure_id}">
                    <h3>{html.escape(caption)}</h3>
                    <img src="data:image/png;base64,{encoded}"
                         alt="{html.escape(caption)}">
                    <figcaption>{html.escape(figure.name)}</figcaption>
                </figure>
            """)
            navigation.append(self._link(caption, figure_id, nested=True))

        content.append("</section>")
        sections.append("\n".join(content))

    @staticmethod
    def _encode_image(path):
        return base64.b64encode(path.read_bytes()).decode("ascii")

    @staticmethod
    def _slug(value):
        return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")

    @staticmethod
    def _link(title, anchor, nested=False):
        css = ' class="nested-link"' if nested else ""
        return (
            f'<a{css} href="#{html.escape(anchor, quote=True)}">'
            f'{html.escape(title)}</a>'
        )

    def _create_document(self, navigation, sections, dataset):
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wine Quality - Model Evaluation Report</title>
<style>
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{ margin: 0; font-family: Arial, sans-serif; background: #f4f6f9; color: #252b36; }}
header {{ background: #243b55; color: white; padding: 30px; }}
header h1 {{ margin: 0 0 10px; }}
.layout {{ display: flex; align-items: flex-start; gap: 25px; padding: 25px; }}
nav {{ position: sticky; top: 20px; min-width: 235px; max-width: 235px; max-height: calc(100vh - 40px); overflow-y: auto; background: white; padding: 20px; border-radius: 8px; }}
nav h3 {{ margin-top: 0; }}
nav a {{ display: block; color: #345678; text-decoration: none; padding: 7px 0; font-size: 14px; }}
nav a:hover {{ text-decoration: underline; }}
nav .nested-link {{ padding-left: 14px; font-size: 12px; }}
main {{ flex: 1; min-width: 0; }}
section {{ background: white; padding: 25px; margin-bottom: 25px; border-radius: 8px; box-shadow: 0 2px 6px rgba(0,0,0,.06); overflow-x: auto; scroll-margin-top: 20px; }}
h2 {{ color: #345678; border-bottom: 2px solid #ddd; padding-bottom: 10px; }}
.results-table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 15px; }}
.results-table th, .results-table td {{ padding: 9px; border: 1px solid #ddd; text-align: right; white-space: nowrap; }}
.results-table th {{ background: #345678; color: white; }}
.results-table tr:nth-child(even) {{ background: #f2f4f7; }}
figure {{ margin: 28px 0; padding: 15px; border: 1px solid #ddd; border-radius: 8px; scroll-margin-top: 20px; }}
figure img {{ display: block; max-width: 100%; height: auto; margin: 15px auto; }}
figcaption {{ text-align: center; color: #777; font-size: 12px; }}
footer {{ padding: 25px; text-align: center; color: #777; }}
@media (max-width: 900px) {{
  .layout {{ display: block; padding: 12px; }}
  nav {{ position: static; max-width: none; max-height: none; margin-bottom: 20px; }}
  section {{ padding: 15px; }}
}}
</style>
</head>
<body>
<header>
<h1>Wine Quality - Model Evaluation Report</h1>
<p>Classification and regression experiments using the UCI Red Wine Quality dataset.</p>
<p>Observations: {dataset.number_of_observations}
&nbsp; | &nbsp; Features: {dataset.number_of_features}
&nbsp; | &nbsp; Test observations: {len(dataset.y_test)}</p>
</header>
<div class="layout">
<nav><h3>Contents</h3>{''.join(navigation)}</nav>
<main>{''.join(sections)}</main>
</div>
<footer>Wine Quality Machine Learning Project</footer>
</body>
</html>
"""
