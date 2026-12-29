# Copyright (c) 2026 Freek van den Berg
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

        self._add_report_introduction(sections, navigation, dataset)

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

    def _add_report_introduction(self, sections, navigation, dataset):
        anchor = "experiment-overview"
        navigation.append(self._link("Experiment Overview", anchor))
        sections.append(f"""
<section id="{anchor}">
<h2>Experiment Overview</h2>
<p>This experiment compares machine-learning models that predict red-wine
quality from physicochemical measurements. The target variable is
<code>quality</code>; the other columns are input features. The project
README describes the original UCI dataset as containing 1,599 observations,
11 input features and quality scores from 3 through 8. The counts below
describe the data actually prepared in this run.</p>
<div class="metric-explainer">
<strong>Dataset used in this run</strong>
<ul>
<li>Prepared observations: {dataset.number_of_observations}</li>
<li>Input features: {dataset.number_of_features}</li>
<li>Held-out test observations: {len(dataset.y_test)}</li>
<li>Quality labels: {", ".join(map(str, dataset.quality_labels))}</li>
</ul>
</div>
<h3>Experimental workflow</h3>
<ol>
<li>Load the UCI red-wine CSV and inspect its structure, data types,
missing values and quality distribution.</li>
<li>Remove incomplete rows, separate the feature matrix
<code>X</code> from target vector <code>y</code>, and convert quality
scores to integers.</li>
<li>Split the observations into 80% training and 20% test data using
<code>random_state=42</code>. Classification uses stratification.</li>
<li>Run five-fold cross-validation on the training data only:
<code>StratifiedKFold</code> for classification and <code>KFold</code>
for regression.</li>
<li>Fit each estimator on the full training partition and evaluate it
on the untouched test partition.</li>
<li>Save result tables, confusion matrices, visualizations and this report.</li>
</ol>
<h3>Why use both classification and regression?</h3>
<p>Classification treats every quality score as a separate category and
predicts one of the known labels. Regression treats quality as a numeric,
ordered quantity and predicts a continuous score. Since wine quality is
ordinal, the distance between scores matters: predicting 6 instead of 7
is a smaller error than predicting 3 instead of 7. MAE and RMSE capture
this distance, while classification metrics show exact-label performance
and class-specific behavior.</p>
<h3>Train/test split and cross-validation</h3>
<p>The held-out test partition is not used to select or fit models during
cross-validation. In five-fold cross-validation, the training partition
is divided into five parts. Each part is used once for validation while
the other four parts are used to fit the model. The mean summarizes
performance across folds; the standard deviation describes variation
between folds. This gives a view of stability in addition to the single
held-out test score.</p>
<h3>Feature scaling and leakage prevention</h3>
<p>Scale-sensitive estimators are wrapped in a scikit-learn
<code>Pipeline</code> containing <code>StandardScaler</code>. For each
feature, standardization subtracts the training-fold mean and divides by
the training-fold standard deviation:</p>
<div class="formula">
z = (x − μ<sub>training</sub>) / σ<sub>training</sub>
</div>
<p>Scaling is therefore fitted separately inside each cross-validation
training fold, rather than being calculated once using all observations.
This helps prevent validation-fold information from leaking into
preprocessing. The scaler is fitted again when the final model is trained
on the complete training partition. Tree-based estimators are not scaled
in this project because decision trees split on feature thresholds and
are generally not dependent on comparable numeric feature scales.</p>
<h3>What the input measurements represent</h3>
<p>The red-wine dataset contains physicochemical measurements as input
variables. These are numeric measurements supplied to the algorithms;
the model does not receive a textual tasting note or a human explanation
of the wine. The target is the quality score. A model learns statistical
relationships between the input columns and scores in the training data.
Its predictions are estimates based on those learned patterns, not a
guarantee of how a person will judge a particular wine.</p>
<h3>Why model results can differ</h3>
<p>Algorithms make different assumptions about the relationship between
features and the target. Linear models learn relatively simple weighted
relationships; nearest-neighbour methods use similarity between
observations; support-vector methods seek decision boundaries or
regression functions under their configured kernel; tree-based methods
learn successive feature-based splits; ensemble methods combine multiple
learners; and neural networks learn layered nonlinear transformations.
Consequently, a model can perform well on one metric and less well on
another. The report evaluates the configured estimators with their
current settings; it does not establish that each algorithm has been
individually optimized.</p>
</section>
""")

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

        content.append("""
<h3>What the timing columns mean</h3>
<p>Cross-validation execution time is the wall-clock duration of the
complete cross-validation call. Mean fit and score times are averages
reported per fold. Final fit time measures fitting on the complete
training partition; prediction time measures inference on the test
partition.</p>
<div class="formula">
<strong>Total Execution Time</strong> =
CV Execution Time + Fit Execution Time + Predict Execution Time
</div>
<p>These are run-specific measurements. They depend on hardware,
parallelism, software versions, system load, data size and estimator
configuration. Cross-validation execution time is the elapsed wall-clock
time for the complete <code>cross_validate</code> call. Mean fit time
and mean score time are averages of per-fold measurements returned by
scikit-learn. With parallel jobs, fold work may overlap, so the sum of
the mean fold timings does not represent the wall-clock duration.</p>
<p>Final fit time is measured separately after cross-validation, when a
fresh cloned estimator is fitted on all training observations. Prediction
time is measured for predictions on the held-out test partition. These
timings do not include every activity in the complete application, such
as initial data loading, report generation, plotting or writing all CSV
files. They should be used to compare models within this run rather than
as guaranteed production response times.</p>
""")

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
        explanations = {
            "classification-results": """
<h3>How to interpret these classification metrics</h3>
<p>Each classifier predicts one discrete quality label. Accuracy is the
fraction of exact matches. Precision asks how many predictions assigned
to a class were correct; recall asks how many actual members of a class
were found. Weighted averages weight each class by its number of test
observations, while macro F1 gives every class equal weight.</p>
<div class="formula">
<strong>Accuracy</strong>: (number of correct predictions) / (number of predictions)<br>
<strong>Precision</strong>: TP / (TP + FP)<br>
<strong>Recall</strong>: TP / (TP + FN)<br>
<strong>F1</strong>: 2 × (Precision × Recall) / (Precision + Recall)<br>
<strong>Weighted F1</strong>: Σ<sub>k</sub> (n<sub>k</sub> / N) × F1<sub>k</sub><br>
<strong>Macro F1</strong>: (1 / K) × Σ<sub>k</sub> F1<sub>k</sub>
</div>
<p>Here TP, FP and FN mean true positives, false positives and false
negatives for a particular class; n<sub>k</sub> is the support of class k,
N is the total number of observations and K is the number of classes.
Higher values are generally better. A large gap between weighted and
macro F1 can indicate that performance differs between frequent and
infrequent classes. Cross-validation means and standard deviations
describe performance variation across the five training folds.</p>
""",
            "regression-results": """
<h3>How to interpret regression metrics</h3>
<p>A regressor predicts a continuous quality score. MAE is the average
absolute distance between prediction and actual score. RMSE also measures
error in quality-score points, but penalizes large errors more strongly.
R² compares the model with a baseline that always predicts the mean
target value.</p>
<div class="formula">
<strong>MAE</strong>: (1 / N) × Σ<sub>i=1</sub><sup>N</sup> |y<sub>i</sub> − ŷ<sub>i</sub>|<br>
<strong>RMSE</strong>: √[(1 / N) × Σ<sub>i=1</sub><sup>N</sup> (y<sub>i</sub> − ŷ<sub>i</sub>)²]<br>
<strong>R²</strong>: 1 − [Σ<sub>i</sub>(y<sub>i</sub> − ŷ<sub>i</sub>)² / Σ<sub>i</sub>(y<sub>i</sub> − ȳ)²]
</div>
<p>In these formulas, y is the actual score, ŷ is the prediction, ȳ is
the mean actual score and N is the number of observations. Lower MAE
and RMSE are better; higher R² is better. MAE gives every absolute
prediction error a linear contribution. If one prediction is wrong by
four quality points, its contribution to the absolute-error sum is four.
RMSE squares each error before averaging, so a four-point error contributes
sixteen to the squared-error sum before the square root is applied. This
makes RMSE more sensitive to occasional large mistakes.</p>
<p>MAE can be read directly in quality-score points. For example, an MAE
of 0.5 means that the average absolute difference between predicted and
actual scores is half a quality point on this test set. It does not mean
that every prediction is within half a point: some errors may be larger
and others smaller. RMSE is also expressed in quality-score points after
taking the square root.</p>
<p>R² compares the model's squared errors with the squared errors from
using the mean actual target as a constant prediction. An R² of 1
represents perfect predictions. An R² of 0 means the model is no better
than that mean baseline in squared-error terms on the evaluated data.
A negative R² means it is worse than the baseline. R² is not the
percentage of predictions that are correct, and it can be negative on
held-out data.</p>
<p>Regression predictions are not rounded before these metrics are
computed. A predicted value such as 6.4 is compared directly with an
actual integer score such as 7, giving an absolute error of 0.6. Rounding
would change the evaluation question and could hide useful information
in the continuous prediction.</p>
<p>Cross-validation MAE and RMSE are reported as positive error values.
The underlying scikit-learn scorers return negative values because its
model-selection convention treats larger scores as better; the evaluation
code reverses the sign when displaying the mean. The reported standard
deviations are unchanged by this sign reversal.</p>
""",
            "model-comparison": """
<h3>Comparing the two task formulations</h3>
<p>Both task types are scored against the same held-out observations.
Classifier outputs are integer labels; regression outputs remain
continuous. This makes the numerical error comparison consistent in
terms of the observations, but the predictions still have different
semantics.</p>
<div class="formula">
<strong>MAE comparison</strong>: MAE<sub>classification</sub> versus MAE<sub>regression</sub><br>
<strong>RMSE comparison</strong>: RMSE<sub>classification</sub> versus RMSE<sub>regression</sub>
</div>
<p>For a classifier, the predicted class is used directly as an integer
quality score. For a regressor, a value such as 6.4 is compared directly
with the actual score; it is not rounded to 6. Consider this table
together with weighted/macro F1 and the confusion matrices. MAE and RMSE
do not capture every aspect of an ordinal classification problem.</p>
<p>For example, suppose the actual quality is 7. A classifier predicting
6 has an absolute error of 1, while a classifier predicting 3 has an
absolute error of 4. Accuracy counts both as incorrect, but MAE and RMSE
distinguish their distance from the true score. This is one reason the
combined comparison is useful for an ordered target.</p>
<p>There are still important differences. Classification is trained to
choose a category, not necessarily to minimize numerical distance between
scores. Regression is trained to estimate a numeric target and may return
values between the available labels. A lower MAE does not automatically
mean a model has better class-wise precision or recall. The best
interpretation therefore uses the combined error table as one view,
alongside the classification-specific metrics and confusion matrices.</p>
""",
            "per-class-results": """
<h3>Why per-class results matter</h3>
<p>Overall averages can hide weak performance on particular quality
labels. This table reports precision, recall, F1 and support for each
class and classifier. Support is the number of actual test observations
in that class. Compare the class-level F1 scores and recall values to
identify labels that are difficult for a model to recognize.</p>
<div class="formula">
<strong>Class F1</strong>: 2 × (Precision × Recall) / (Precision + Recall)
</div>
<p>A low recall means that many actual examples of that class were
assigned to other labels. A low precision means that predictions of
that class often came from other actual labels.</p>
<p>Support is important when reading this table. A metric based on a
small number of examples can change substantially when only a few
observations are classified differently. A class with high support
contributes more to weighted averages, but a rare class contributes
equally to macro F1. Do not compare class F1 values without also checking
support and the confusion matrix.</p>
"""
        }
        if anchor in explanations:
            content.append(explanations[anchor])
        elif anchor == "predictions":
            content.append("""
<h3>Reading actual and predicted values</h3>
<p>Each row corresponds to one held-out test observation. The Actual
column contains the true quality score; the other columns contain each
model's prediction for that same observation. Classifier columns contain
discrete labels, while regressor columns may contain decimal values.
Large absolute differences indicate larger individual prediction errors.</p>
<div class="formula">
<strong>Individual absolute error</strong>: |y<sub>i</sub> − ŷ<sub>i</sub>|
</div>
<p>Use this table to inspect individual examples; use aggregate metrics
above to summarize performance over the full test set. The row order is
the order of the held-out test observations and does not imply a ranking
or time sequence. A useful manual inspection is to identify observations
where models disagree, then compare the size and direction of their
errors. This can reveal whether a model tends to overpredict or
underpredict quality, although the full set of rows should be considered
before drawing a general conclusion.</p>
""")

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
            "<p>Rows represent actual quality labels; columns represent predictions.</p>",
            """
<h3>How to read a confusion matrix</h3>
<p>Each cell counts observations with the row's actual class and the
column's predicted class. Correct predictions lie on the main diagonal.
Off-diagonal cells show the direction and frequency of class confusion.
For example, a count in row 7 and column 6 represents wines whose actual
quality was 7 but which the model predicted as 6.</p>
<div class="formula">
<strong>Recall for class k</strong>: C<sub>kk</sub> / Σ<sub>j</sub> C<sub>kj</sub><br>
<strong>Precision for class k</strong>: C<sub>kk</sub> / Σ<sub>i</sub> C<sub>ik</sub>
</div>
<p>C<sub>ij</sub> is the count in actual-class row i and predicted-class
column j. Row totals are actual class support; column totals are the
number of predictions assigned to each class. A row with many values
outside the diagonal indicates that the model often fails to recognize
that actual class. A column with many off-diagonal values indicates that
the model frequently assigns other actual classes to that predicted
label.</p>
<p>Because quality labels are ordered, it is useful to distinguish
nearby confusions from distant confusions. Confusing quality 6 with 7
is different in magnitude from confusing 6 with 3. The matrix makes
these patterns visible, while MAE and RMSE summarize the numerical
distance. A confusion matrix contains counts, not percentages; compare
row totals before concluding that one class has a higher error rate
than another.</p>
"""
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
            """
<p>These figures visualize model comparisons and diagnostic information.
Use the captions and explanations below each figure to understand what
is plotted and which direction indicates better performance.</p>
"""
        ]

        for figure in figures:
            figure_id = "figure-" + self._slug(figure.stem)
            caption = figure.stem.replace("_", " ").title()
            encoded = self._encode_image(figure)
            explanation = self._figure_explanation(figure.stem)
            content.append(f"""
                <figure id="{figure_id}">
                    <h3>{html.escape(caption)}</h3>
                    <img src="data:image/png;base64,{encoded}"
                         alt="{html.escape(caption)}">
                    <figcaption>{html.escape(figure.name)}</figcaption>
                    <div class="figure-explanation">{explanation}</div>
                </figure>
            """)
            navigation.append(self._link(caption, figure_id, nested=True))

        content.append("</section>")
        sections.append("\n".join(content))

    @staticmethod
    def _figure_explanation(stem):
        name = stem.lower()
        if "classification_comparison" in name:
            return ("<p>This chart compares weighted F1 across classifiers. "
                    "Longer bars indicate higher weighted F1 and therefore "
                    "a better balance of precision and recall, weighted by "
                    "class support. Check macro F1 and per-class results too, "
                    "because weighted F1 can hide weak minority-class results.</p>")
        if "regression_comparison" in name:
            return ("<p>This chart compares MAE and RMSE for regressors. "
                    "Shorter bars indicate smaller errors. RMSE is more "
                    "sensitive to large errors than MAE; a model with a "
                    "relatively larger RMSE may make occasional larger mistakes.</p>")
        if "actual_vs_predicted" in name:
            return ("<p>Each point represents a held-out test observation. "
                    "The horizontal axis is the actual quality and the "
                    "vertical axis is the predicted quality. The dashed "
                    "diagonal represents perfect predictions (ŷ = y). "
                    "Points close to the line have small errors; points "
                    "farther away have larger errors.</p>"
                    "<div class='formula'>Perfect prediction line: ŷ = y</div>")
        if "confusion_matrix" in name:
            return ("<p>The diagonal cells represent correct classifications. "
                    "Off-diagonal cells indicate which actual quality labels "
                    "were predicted as other labels. Read rows as actual "
                    "classes and columns as predicted classes.</p>")
        if "feature_importance" in name:
            return ("<p>Longer bars indicate larger values of the fitted "
                    "Random Forest estimator's feature-importance measure. "
                    "This describes how the fitted model uses features; it "
                    "does not prove that a feature causes wine quality to change. "
                    "Correlated features can also share or distort importance.</p>")
        return ("<p>Use this visualization together with the corresponding "
                "metric tables. A plot is a compact view of the measured "
                "results, not a substitute for checking the underlying metrics.</p>")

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


    def _add_explanatory_sections(self, sections, navigation, dataset):
        """Add detailed guidance so readers can understand the experiment and results."""
        anchor = "how-to-read-this-report"
        navigation.append(self._link("How to Read This Report", anchor))
        sections.append(f"""
<section id="{anchor}">
<h2>How to Read This Report</h2>
<p>This report compares machine-learning approaches for predicting the quality
score of red wine from physicochemical measurements. It contains two different
formulations of the prediction task: classification and regression. The results
are based on the same prepared dataset and the same held-out test observations,
which makes their numerical prediction errors easier to compare.</p>

<h3>What the experiment does</h3>
<ol>
<li><strong>Load the data.</strong> The project reads the red-wine CSV dataset.
The target column is <code>quality</code>; the remaining columns are used as
input features.</li>
<li><strong>Prepare the data.</strong> Incomplete rows are removed. The target
is converted to integer quality labels, and the target column is separated
from the feature columns.</li>
<li><strong>Create the hold-out split.</strong> The data is divided into
training and test partitions. The configured test fraction is 20%, and the
random state is 42. Classification uses stratification so that the class
distribution is represented in the split.</li>
<li><strong>Evaluate candidate models.</strong> Each model is assessed with
five-fold cross-validation on the training partition, then fitted on the
complete training partition and evaluated on the held-out test partition.</li>
<li><strong>Save and visualize results.</strong> The project writes metric
tables, confusion matrices, figures and this HTML report.</li>
</ol>

<h3>Dataset overview</h3>
<p>The project README describes the source dataset as containing 1,599 red-wine
observations, 11 physicochemical input features and integer quality scores
from 3 through 8. The report header shows the number of observations and
features actually available after the project's preparation step, together
with the number of test observations. These displayed counts should be used
when interpreting the current run.</p>
<p>The model receives the physicochemical feature columns as inputs. The
<code>quality</code> column is the value being predicted. The report does not
establish that any individual feature causes a particular quality score;
predictive association should not be interpreted as causation.</p>

<h3>Classification and regression: what is different?</h3>
<p><strong>Classification</strong> treats each quality score as a separate
class. A classifier returns one of the quality labels seen in the training
data. This is a natural way to ask, “Which quality category does this wine
belong to?” Classification metrics such as accuracy, precision, recall and
F1 describe how well the predicted labels match the actual labels.</p>
<p><strong>Regression</strong> treats quality as a numeric target. A regressor
returns a continuous numerical prediction, which may fall between integer
quality labels. Regression metrics such as MAE, RMSE and R² describe the
numerical distance between predictions and actual scores.</p>
<p>Quality scores are ordered: predicting 6 when the actual score is 7 is a
smaller error than predicting 3. MAE and RMSE reflect this ordering, unlike
plain accuracy. However, the two task types still produce different kinds of
outputs: classifiers predict discrete labels, while regressors predict
continuous values.</p>

<h3>How the data split and cross-validation work</h3>
<p>The test partition is held out from cross-validation and is used for the
final test-set metrics. Cross-validation is run only on the training
partition. In five-fold cross-validation, the training data is divided into
five folds; each fold is used as a validation fold while the remaining folds
are used to fit the model. The reported cross-validation mean summarizes
performance across folds, while the standard deviation indicates how much
the fold scores varied.</p>
<p>Classification uses <code>StratifiedKFold</code>, which aims to preserve
class proportions in each fold. Regression uses ordinary
<code>KFold</code>. Both use shuffling and the configured random state.
Cross-validation results are useful for assessing consistency on the
training data; the held-out test results provide a separate final evaluation.</p>

<h3>Feature scaling and data leakage</h3>
<p>Some algorithms are sensitive to the scale of their input features. For
those estimators, the project places <code>StandardScaler</code> and the
estimator together in a scikit-learn pipeline. Because the pipeline is
evaluated inside cross-validation, the scaler is fitted on each fold's
training portion rather than on the entire dataset before splitting. This
helps prevent information from a validation fold leaking into the scaling
step. Tree-based estimators are used without standard scaling in this
project.</p>

<h3>Classification metrics</h3>
<ul>
<li><strong>Accuracy:</strong> the fraction of test observations for which
the predicted class exactly matches the actual class.</li>
<li><strong>Precision:</strong> among observations assigned to a class,
how often that assignment is correct. Weighted precision averages class
precision values using each class's support.</li>
<li><strong>Recall:</strong> among observations that truly belong to a class,
how many are identified. Weighted recall uses class support as its weights.</li>
<li><strong>Weighted F1:</strong> the support-weighted average of class-level
F1 scores. F1 combines precision and recall using their harmonic mean.</li>
<li><strong>Macro F1:</strong> the unweighted average of the F1 scores for
the individual classes. Each class contributes equally, regardless of how
many observations it contains.</li>
<li><strong>Confusion matrix:</strong> a count table comparing actual and
predicted classes. Rows represent actual labels and columns represent
predicted labels. The diagonal contains correct predictions; off-diagonal
cells show which classes were confused.</li>
</ul>
<p>Weighted metrics are influenced more by classes with more observations.
Macro F1 gives rare and frequent classes equal weight, so a gap between
weighted F1 and macro F1 can be a useful signal that performance differs
across classes. Inspect the per-class table and confusion matrices to see
where those differences occur.</p>

<h3>Regression metrics</h3>
<ul>
<li><strong>MAE (Mean Absolute Error):</strong> the average absolute
difference between predicted and actual quality scores. It is expressed
in quality-score points and is relatively easy to interpret.</li>
<li><strong>RMSE (Root Mean Squared Error):</strong> the square root of the
average squared prediction error. Larger errors have a stronger influence
on RMSE than on MAE.</li>
<li><strong>R² (coefficient of determination):</strong> indicates how well
the predictions account for variation in the target compared with a
constant-mean baseline. A value closer to 1 indicates a better fit; a
negative test-set value means the model performs worse on that test set
than the mean-prediction baseline.</li>
</ul>
<p>For MAE and RMSE, lower values indicate smaller prediction errors. For
R², higher values indicate a better fit relative to the baseline.</p>

<h3>Comparing classification and regression fairly</h3>
<p>The combined comparison table reports MAE and RMSE for both task types
on the same held-out observations. For classifiers, the predicted class
labels are integer quality scores. For regressors, the continuous
predictions are retained: they are <strong>not rounded</strong> before
MAE and RMSE are calculated. Therefore, a regression prediction such as
6.4 is compared directly with the actual score rather than first being
converted to an integer.</p>
<p>This comparison is useful for understanding numerical error, but it does
not make classification and regression identical tasks. Consider the
classification metrics, per-class results and confusion matrices as well
as the combined error table when drawing conclusions.</p>

<h3>Execution-time measurements</h3>
<p>The execution-time table separates the wall-clock time for the complete
cross-validation operation from the average fit and scoring times reported
by scikit-learn for individual folds. It also reports the time for fitting
the final model on the full training partition and predicting the test
partition. Total Execution Time is calculated as cross-validation
wall-clock time plus final fit time plus test prediction time.</p>
<p>Execution times can depend on the machine, available CPU resources,
software versions and parallel execution. They should therefore be treated
as measurements from this run, not as universal speed guarantees. The
cross-validation wall-clock duration and the mean per-fold timings describe
different measurements and should not be added together as if they were
the same quantity.</p>

<h3>Understanding the figures</h3>
<ul>
<li><strong>Classification comparison:</strong> compares models using
weighted F1. Higher values are better.</li>
<li><strong>Regression comparison:</strong> compares MAE and RMSE. Lower
values are better.</li>
<li><strong>Actual versus predicted:</strong> plots test-set actual scores
against predictions from the regression model with the lowest held-out
MAE. Points closer to the diagonal reference line have smaller errors.</li>
<li><strong>Confusion matrices:</strong> show the distribution of correct
and incorrect class predictions for each classifier.</li>
<li><strong>Feature importance:</strong> when available, displays the
feature-importance values exposed by the fitted Random Forest model.
These values describe the model's internal importance measure; they do
not establish causality and should not automatically be interpreted as
the effect of changing a feature.</li>
</ul>

<h3>How to interpret model rankings</h3>
<p>There is no single metric that captures every aspect of model quality.
For classification, use weighted F1 alongside accuracy, macro F1,
per-class metrics and confusion matrices. For regression, use MAE and
RMSE together, and consider R² for context. Compare cross-validation
summaries with test-set performance: a large difference may indicate that
performance is sensitive to the particular data split, although it does
not by itself identify the reason.</p>
<p>When comparing models, also consider execution time and whether the
model's prediction behavior is appropriate for the intended use. A model
with the smallest numerical error is not automatically the best choice
for every application.</p>

<h3>Limitations and responsible interpretation</h3>
<ul>
<li>This is an educational model-comparison experiment, not a validated
production wine-grading system.</li>
<li>The results depend on the dataset, selected features, train/test split,
random seed, estimator settings and software environment.</li>
<li>The test partition is a single hold-out sample. Different splits or
external data may produce different results.</li>
<li>Quality is ordinal, while the regression formulation treats it as a
numeric target. MAE and RMSE are informative but do not capture every
aspect of ordinal classification.</li>
<li>The project evaluates the configured estimators; it does not perform
hyperparameter optimization as part of this workflow.</li>
<li>Feature importance is not a causal explanation. Further analysis,
such as permutation importance or SHAP, would be needed for additional
forms of model explanation.</li>
</ul>

<h3>Reproducibility</h3>
<p>The project configures a fixed random state of 42 for the train/test
split, cross-validation shuffling and stochastic estimators where
applicable. Reproducibility can still depend on package versions and
execution environment. The README suggests recording installed package
versions with <code>pip freeze &gt; environment.txt</code>.</p>
<p><strong>Current run:</strong> {dataset.number_of_observations} prepared
observations, {dataset.number_of_features} input features and
{len(dataset.y_test)} held-out test observations.</p>
</section>
""")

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
.formula {{ background: #f2f4f7; border-left: 4px solid #789; padding: 12px 16px; margin: 14px 0; line-height: 1.8; overflow-x: auto; }}
.metric-explainer {{ background: #f7f8fa; border: 1px solid #ddd; padding: 12px 18px; border-radius: 6px; }}
.figure-explanation {{ line-height: 1.55; margin-top: 12px; }}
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
