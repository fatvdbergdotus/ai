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
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "wine-quality/winequality-red.csv"
)
TARGET_COLUMN = "quality"
OUTPUT_DIRECTORY = "wine_quality_results"


def main():
    # 1. Load and prepare the dataset
    dataset = Dataset(
        data_url=DATA_URL,
        target_column=TARGET_COLUMN,
        test_size=0.20,
        random_state=RANDOM_STATE,
        cv_splits=5
    )

    # 2. Create model collections
    models = Models(random_state=RANDOM_STATE)
    classifiers = models.get_classifiers()
    regressors = models.get_regressors()

    print(f"\nClassifiers: {len(classifiers)}")
    print(f"Regressors: {len(regressors)}")

    # 3. Train and evaluate
    evaluation = Evaluation(dataset, n_jobs=-1)
    evaluation.evaluate_classifiers(classifiers)
    evaluation.evaluate_regressors(regressors)

    # 4. Save CSV results
    saver = ResultsSaver(OUTPUT_DIRECTORY)
    comparison = saver.save_all(evaluation)

    print("\nClassification vs regression:")
    print(comparison.to_string(index=False))

    # 5. Generate figures before HTML so they can be embedded
    visualization = Visualization(
        dataset, evaluation, output_dir=OUTPUT_DIRECTORY
    )
    visualization.generate_all()

    # 6. Generate one self-contained HTML report
    report_generator = HTMLReportGenerator(
        output_dir=OUTPUT_DIRECTORY
    )
    report_path = report_generator.generate(evaluation, dataset)

    # 6b. Generate a separate Dutch-language HTML report.
    dutch_report_generator = DutchHTMLReportGenerator(
        output_dir=OUTPUT_DIRECTORY
    )
    dutch_report_path = dutch_report_generator.generate(evaluation, dataset)

    print(f"\nEnglish HTML report generated: {report_path.resolve()}")
    print(f"Dutch HTML report generated: {dutch_report_path.resolve()}")

    # 7. Archive all results, then remove the unzipped results directory.
    results_directory = Path(OUTPUT_DIRECTORY)
    zip_path = Path(f"{OUTPUT_DIRECTORY}.zip")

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
