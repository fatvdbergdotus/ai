from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import (
    LogisticRegression, RidgeClassifier, SGDClassifier,
    PassiveAggressiveClassifier, LinearRegression, Ridge, Lasso,
    ElasticNet, SGDRegressor
)
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, HistGradientBoostingClassifier,
    RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor
)
from sklearn.svm import SVC, LinearSVC, SVR
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier, MLPRegressor


class Models:
    """Factory for the classification and regression estimators."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    @staticmethod
    def _scaled(estimator):
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

    def get_classifiers(self):
        rs = self.random_state
        return {
            "Logistic Regression": self._scaled(
                LogisticRegression(max_iter=3000, random_state=rs)
            ),
            "Ridge Classifier": self._scaled(RidgeClassifier()),
            "SGD Classifier": self._scaled(
                SGDClassifier(max_iter=3000, tol=1e-3, random_state=rs)
            ),
            "Passive Aggressive": self._scaled(
                PassiveAggressiveClassifier(max_iter=3000, random_state=rs)
            ),
            "Decision Tree": DecisionTreeClassifier(random_state=rs),
            "Extra Tree": ExtraTreeClassifier(random_state=rs),
            "Random Forest": RandomForestClassifier(
                n_estimators=300, random_state=rs, n_jobs=-1
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=300, random_state=rs, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(random_state=rs),
            "AdaBoost": AdaBoostClassifier(random_state=rs),
            "Histogram Gradient Boosting": HistGradientBoostingClassifier(
                random_state=rs
            ),
            "Linear SVM": self._scaled(
                LinearSVC(max_iter=10000, random_state=rs)
            ),
            "SVM Linear Kernel": self._scaled(
                SVC(kernel="linear", random_state=rs)
            ),
            "SVM RBF Kernel": self._scaled(
                SVC(kernel="rbf", random_state=rs)
            ),
            "SVM Polynomial Kernel": self._scaled(
                SVC(kernel="poly", degree=3, random_state=rs)
            ),
            "K Nearest Neighbours": self._scaled(
                KNeighborsClassifier(n_neighbors=5)
            ),
            "Radius Neighbours": self._scaled(
                RadiusNeighborsClassifier(
                    radius=2.0, outlier_label="most_frequent"
                )
            ),
            "Gaussian Naive Bayes": self._scaled(GaussianNB()),
            "Linear Discriminant Analysis": self._scaled(
                LinearDiscriminantAnalysis()
            ),
            "Quadratic Discriminant Analysis": self._scaled(
                QuadraticDiscriminantAnalysis()
            ),
            "Multi-Layer Perceptron": self._scaled(
                MLPClassifier(
                    hidden_layer_sizes=(100,),
                    max_iter=1500,
                    early_stopping=True,
                    random_state=rs
                )
            ),
        }

    def get_regressors(self):
        rs = self.random_state
        return {
            "Dummy Regression": __import__(
                "sklearn.dummy", fromlist=["DummyRegressor"]
            ).DummyRegressor(strategy="mean"),
            "Linear Regression": self._scaled(LinearRegression()),
            "Ridge Regression": self._scaled(Ridge()),
            "Lasso Regression": self._scaled(Lasso(max_iter=10000)),
            "Elastic Net": self._scaled(ElasticNet(max_iter=10000, random_state=rs)),
            "Decision Tree Regression": DecisionTreeRegressor(random_state=rs),
            "Random Forest Regression": RandomForestRegressor(
                n_estimators=300, random_state=rs, n_jobs=-1
            ),
            "Extra Trees Regression": ExtraTreesRegressor(
                n_estimators=300, random_state=rs, n_jobs=-1
            ),
            "Gradient Boosting Regression": GradientBoostingRegressor(random_state=rs),
            "Histogram Gradient Boosting Regression": HistGradientBoostingRegressor(
                random_state=rs
            ),
            "K Nearest Neighbours Regression": self._scaled(
                KNeighborsRegressor(n_neighbors=5)
            ),
            "Support Vector Regression": self._scaled(SVR()),
            "Multi-Layer Perceptron Regression": self._scaled(
                MLPRegressor(
                    hidden_layer_sizes=(100,),
                    max_iter=2000,
                    early_stopping=True,
                    random_state=rs
                )
            ),
        }
