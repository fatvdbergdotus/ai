from dataset import WineQualityDataset
from models import Models
from evaluation import Evaluation
from results_saver import ResultsSaver
from visualization import Visualization
from html_report_generator import HTMLReportGenerator


def main():
    # 1. Load and prepare the dataset
    dataset = WineQualityDataset(
        test_size=0.20,
        random_state=42,
        cv_splits=5
    )
    dataset.load()
    dataset.explore()
    dataset.prepare()
    dataset.split()

    # 2. Create model collections
    models = Models(random_state=42)
    classifiers = models.get_classifiers()
    regressors = models.get_regressors()

    print(f"\nClassifiers: {len(classifiers)}")
    print(f"Regressors: {len(regressors)}")

    # 3. Train and evaluate
    evaluation = Evaluation(dataset, n_jobs=-1)
    evaluation.evaluate_classifiers(classifiers)
    evaluation.evaluate_regressors(regressors)

    # 4. Save CSV results
    saver = ResultsSaver("wine_quality_results")
    comparison = saver.save_all(evaluation)

    print("\nClassification vs regression:")
    print(comparison.to_string(index=False))

    # 5. Generate figures before HTML so they can be embedded
    visualization = Visualization(
        dataset, evaluation, output_dir="wine_quality_results"
    )
    visualization.generate_all()

    # 6. Generate one self-contained HTML report
    report_generator = HTMLReportGenerator(
        output_dir="wine_quality_results"
    )
    report_path = report_generator.generate(evaluation, dataset)

    print(f"\nFinished. Open this report in your browser:\n{report_path.resolve()}")


if __name__ == "__main__":
    main()
