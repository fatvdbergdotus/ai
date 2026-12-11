from pathlib import Path

import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split


class Dataset:
    """Load, inspect, prepare and split the UCI red-wine quality dataset."""

    def __init__(self, data_url, target_column, test_size=0.20, random_state=42, data_path=None, cv_splits=5):
        self.data_url = data_url
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.data_path = Path(data_path) if data_path else None
        self.cv_splits = cv_splits

        self.dataframe = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.classification_cv = StratifiedKFold(
            n_splits=cv_splits, shuffle=True, random_state=random_state
        )
        self.regression_cv = KFold(
            n_splits=cv_splits, shuffle=True, random_state=random_state
        )

        self.load()
        self.explore()
        self.prepare()
        self.split()

    def load(self):
        """Load from a local CSV if supplied; otherwise download from UCI."""
        if self.data_path:
            self.dataframe = pd.read_csv(self.data_path, sep=";")
        else:
            self.dataframe = pd.read_csv(self.data_url, sep=";")

        if self.target_column not in self.dataframe.columns:
            raise ValueError(f"Dataset must contain '{self.target_column}' column.")

        return self.dataframe

    def explore(self):
        self._ensure_loaded()
        print("\nDataset shape:", self.dataframe.shape)
        print("\nFirst rows:\n", self.dataframe.head())
        print("\nData types:\n", self.dataframe.dtypes)
        print("\nMissing values:\n", self.dataframe.isna().sum())
        print("\nQuality distribution:\n", self.dataframe[self.target_column].value_counts().sort_index())
        print("\nDescriptive statistics:\n", self.dataframe.describe())
        return self.dataframe.describe()

    def prepare(self):
        self._ensure_loaded()

        # The UCI file is normally complete, but remove any incomplete rows
        # rather than silently passing missing values into estimators.
        self.dataframe = self.dataframe.dropna().copy()
        self.X = self.dataframe.drop(columns=[self.target_column])
        self.y = self.dataframe[self.target_column].astype(int)

        return self.X, self.y

    def split(self):
        self._ensure_prepared()

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.y,
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    def load_and_prepare(self):
        self.load()
        self.prepare()
        self.split()
        return self

    @property
    def feature_names(self):
        self._ensure_prepared()
        return list(self.X.columns)

    @property
    def quality_labels(self):
        self._ensure_prepared()
        return sorted(self.y.unique().tolist())

    @property
    def number_of_features(self):
        self._ensure_prepared()
        return self.X.shape[1]

    @property
    def number_of_observations(self):
        self._ensure_prepared()
        return len(self.X)

    def _ensure_loaded(self):
        if self.dataframe is None:
            raise RuntimeError("Dataset is not loaded. Call load() first.")

    def _ensure_prepared(self):
        if self.X is None or self.y is None:
            raise RuntimeError("Dataset is not prepared. Call prepare() first.")
