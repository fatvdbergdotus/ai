from dataset import Dataset
from models import Models
from evaluation import Evaluation
from results_saver import ResultsSaver
from visualization_nl import Visualization
from html_report_generator import HTMLReportGenerator
from html_report_generator_nl import DutchHTMLReportGenerator
from pathlib import Path
import shutil
import zipfile

RANDOM_STATE = 42

def main():
    data_sources = [
        {"data_url": ("datasets/Dry_Bean_Dataset.csv")
                    , "target_column": "Class"
                    , "output_directory": "dry_bean_results"
        },
        {"data_url": ("https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv")
                    , "target_column": "quality"
                    , "output_directory": "wine_quality_results"
        },
    ]

    # Evaluate each data source in the list of data sources
    for data_source in data_sources:
        print(f"\nEvaluating data source: {data_source['data_url']}")
        evaluate_one_data_source(data_source)
        print(f"Output zipped to: {data_source['output_directory']}.zip")

def evaluate_one_data_source(data_source, random_state=RANDOM_STATE):
    # 0. Extract basic information from the data source dictionary
    data_url = data_source["data_url"]
    output_directory = data_source["output_directory"]
    target_column = data_source["target_column"]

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

    # 5. Generate figures before HTML so they can be embedded
    visualization = Visualization(
        dataset, evaluation, output_dir=output_directory
    )
    visualization.generate_all()

    # 6. Generate one self-contained HTML report
    report_generator = HTMLReportGenerator(
        output_dir=output_directory
    )
    report_path = report_generator.generate(evaluation, dataset)

    # 6b. Generate a separate Dutch-language HTML report.
    dutch_report_generator = DutchHTMLReportGenerator(
        output_dir=output_directory
    )
    dutch_report_path = dutch_report_generator.generate(evaluation, dataset)

    print(f"\nEnglish HTML report generated: {report_path.resolve()}")
    print(f"Dutch HTML report generated: {dutch_report_path.resolve()}")

    # 7. Archive all results, then remove the unzipped results directory.
    results_directory = Path(output_directory)
    zip_path = Path(f"{output_directory}.zip")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in results_directory.rglob("*"):
            if file_path.is_file():
                archive.write(
                    file_path,
                    arcname=file_path.relative_to(results_directory.parent)
                )

    # Remove the original results only after the ZIP has been created successfully.
    shutil.rmtree(results_directory)

    print(f"\nFinished. Results archived to: {zip_path.resolve()}")
    print("The unzipped results directory has been deleted.")


if __name__ == "__main__":
    main()
