# Copyright (c) 2026 Freek van den Berg
from dataset import Dataset
from models import Models
from evaluation import Evaluation
from results_saver import ResultsSaver
from visualization import Visualization as EnglishVisualization
from html_report_generator import HTMLReportGenerator
from html_report_generator_nl import DutchHTMLReportGenerator
from pathlib import Path
import ast

from results_archiver import ResultsArchiver

RANDOM_STATE = 42                   # Fixed random state for reproducibility across runs
OUTPUT_SUBDIRECTORY = "output/"     # Base directory where all output for different datasets will be stored


def load_data_sources(config_path="datasets.config"):
    """Read dataset definitions from the Python-literal datasets.config file."""
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {config_file}")
    data_sources = ast.literal_eval(config_file.read_text(encoding="utf-8"))
    if not isinstance(data_sources, list):
        raise ValueError("datasets.config must contain a list of dataset definitions.")
    required = {"data_url", "target_column", "output_directory"}
    for index, source in enumerate(data_sources, start=1):
        if not isinstance(source, dict) or not required.issubset(source):
            raise ValueError(f"Dataset definition {index} must contain {sorted(required)}")
    return data_sources


def main():
    data_sources = load_data_sources()
    
    for data_source in data_sources:
        print(f"\nEvaluating data source: {data_source['data_url']}")
        full_output_directory = OUTPUT_SUBDIRECTORY + data_source["output_directory"]
        evaluate_one_data_source(data_source["data_url"], full_output_directory, data_source["target_column"], random_state=RANDOM_STATE)
        archive_path = ResultsArchiver().zip_and_remove(full_output_directory)
        print(f"Output zipped to: {archive_path}")


def evaluate_one_data_source(data_url, output_directory, target_column, random_state=RANDOM_STATE):
    # 1. Load and prepare the dataset
    dataset = Dataset(
        data_url=data_url,
        target_column=target_column,
        test_size=0.20,
        random_state=random_state,
        cv_splits=5
    )

    # 2. Create model collections
    models = Models(random_state=random_state)
    classifiers = models.get_classifiers()
    regressors = models.get_regressors()

    print(f"\nClassifiers: {len(classifiers)}")
    print(f"Regressors: {len(regressors)}")

    # 3. Train and evaluate
    evaluation = Evaluation(dataset, n_jobs=-1)
    evaluation.evaluate_classifiers(classifiers)
    evaluation.evaluate_regressors(regressors)

    # 4. Save CSV results
    saver = ResultsSaver(output_directory)
    comparison = saver.save_all(evaluation)

    print("\nClassification vs regression:")
    print(comparison.to_string(index=False))

    # 5. Generate visualizations once, using English labels and filenames.
    # Both HTML reports reference these same English PNG files by relative filename.
    EnglishVisualization(
        dataset, evaluation, output_dir=output_directory
    ).generate_all()

    # 6. Generate English and Dutch reports that reference shared English PNG files.
    report_generator = HTMLReportGenerator(output_dir=output_directory)
    report_path = report_generator.generate(evaluation, dataset)

    dutch_report_generator = DutchHTMLReportGenerator(output_dir=output_directory)
    dutch_report_path = dutch_report_generator.generate(evaluation, dataset)

    print(f"\nEnglish HTML report generated: {report_path.resolve()}")
    print(f"Dutch HTML report generated: {dutch_report_path.resolve()}")

if __name__ == "__main__":
    main()
