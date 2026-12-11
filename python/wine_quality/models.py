"""Model factory for the Wine Quality project.

Creates classification and regression estimators. Scaling is kept inside
scikit-learn Pipelines so that cross-validation does not leak information
from validation folds into the scaler.
"""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
    RidgeClassifier,
    SGDClassifier,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
    RadiusNeighborsClassifier,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR, LinearSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier, DecisionTreeRegressor


class Models:
    """Factory for the classifiers and regressors used in the project."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    @staticmethod
    def _scaled(estimator):
        """Return an estimator with scaling performed within each CV fold."""
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

    def get_classifiers(self):
        """Return the project's classification models."""
        return {
            "Logistic Regression": self._scaled(
                LogisticRegression(max_iter=5000, random_state=self.random_state)
            ),
            "Ridge Classifier": self._scaled(
                RidgeClassifier()
            ),
            "SGD Classifier": self._scaled(
                SGDClassifier(max_iter=2000, tol=1e-3, random_state=self.random_state)
            ),
            "Passive Aggressive": self._scaled(
                __import__(
                    "sklearn.linear_model", fromlist=["PassiveAggressiveClassifier"]
                ).PassiveAggressiveClassifier(
                    max_iter=2000, random_state=self.random_state
                )
            ),
            "Decision Tree": DecisionTreeClassifier(random_state=self.random_state),
            "Extra Tree": ExtraTreeClassifier(random_state=self.random_state),
            "Random Forest": RandomForestClassifier(
                n_estimators=300, random_state=self.random_state, n_jobs=-1
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=300, random_state=self.random_state, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                random_state=self.random_state
            ),
            "AdaBoost": AdaBoostClassifier(random_state=self.random_state),
            "Histogram Gradient Boosting": HistGradientBoostingClassifier(
                random_state=self.random_state
            ),
            "Linear SVM": self._scaled(
                LinearSVC(max_iter=10000, random_state=self.random_state)
            ),
            "SVM Linear Kernel": self._scaled(
                SVC(kernel="linear", random_state=self.random_state)
            ),
            "SVM RBF Kernel": self._scaled(
                SVC(kernel="rbf", random_state=self.random_state)
            ),
            "SVM Polynomial Kernel": self._scaled(
                SVC(kernel="poly", degree=3, random_state=self.random_state)
            ),
            "K Nearest Neighbours": self._scaled(
                KNeighborsClassifier(n_neighbors=5)
            ),
            "Radius Neighbours": self._scaled(
                RadiusNeighborsClassifier(
                    radius=2.0, outlier_label="most_frequent"
                )
            ),
            "Gaussian Naive Bayes": GaussianNB(),
            "Linear Discriminant Analysis": self._scaled(
                LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            ),
            "Multi-Layer Perceptron": self._scaled(
                MLPClassifier(
                    hidden_layer_sizes=(100,),
                    max_iter=2000,
                    early_stopping=True,
                    random_state=self.random_state,
                )
            ),
        }

    def get_regressors(self):
        """Return the project's regression models."""
        return {
            "Dummy Regression": DummyRegressor(strategy="mean"),
            "Linear Regression": self._scaled(LinearRegression()),
            "Ridge Regression": self._scaled(Ridge()),
            "Lasso Regression": self._scaled(Lasso(max_iter=10000)),
            "Elastic Net": self._scaled(ElasticNet(max_iter=10000)),
            "Decision Tree Regression": DecisionTreeRegressor(
                random_state=self.random_state
            ),
            "Random Forest Regression": RandomForestRegressor(
                n_estimators=300, random_state=self.random_state, n_jobs=-1
            ),
            "Extra Trees Regression": ExtraTreesRegressor(
                n_estimators=300, random_state=self.random_state, n_jobs=-1
            ),
            "Gradient Boosting Regression": GradientBoostingRegressor(
                random_state=self.random_state
            ),
            "Histogram Gradient Boosting Regression": HistGradientBoostingRegressor(
                random_state=self.random_state
            ),
            "K Nearest Neighbours Regression": self._scaled(
                KNeighborsRegressor(n_neighbors=5)
            ),
            "Support Vector Regression": self._scaled(SVR(kernel="rbf")),
            "Multi-Layer Perceptron Regression": self._scaled(
                MLPRegressor(
                    hidden_layer_sizes=(100,),
                    max_iter=2000,
                    early_stopping=True,
                    random_state=self.random_state,
                )
            ),
        }
