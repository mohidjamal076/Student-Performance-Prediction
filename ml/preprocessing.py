"""Data loading, target creation, feature engineering, preprocessing, split."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42
MODEL_VERSION = "4.0.0"
TARGET = "G3"
LABELS = ["Poor", "Average", "Good"]
EXPECTED = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic", "famrel", "freetime", "goout", "Dalc", "Walc",
    "health", "absences", "G1", "G2", "G3",
]
# What the model sees, and therefore what the app's form has to ask.
INPUTS = ["G1", "G2", "failures", "absences", "studytime", "Medu", "Fedu",
          "internet", "age", "subject"]
# There is no student ID. Rows that agree on all of these are treated as one
# student (the matching used in the dataset authors' merge script).
GROUP_KEYS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
              "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet"]
SUBJECTS = ["Math", "Portuguese"]


# name -> (columns it needs, how to calculate it)
CANDIDATE_FEATURES = {
    "grade_mean": (["G1", "G2"], lambda d: (d["G1"] + d["G2"]) / 2),
    "grade_trend": (["G1", "G2"], lambda d: d["G2"] - d["G1"]),
    "parent_edu": (["Medu", "Fedu"], lambda d: (d["Medu"] + d["Fedu"]) / 2),
    "log_absences": (["absences"], lambda d: np.log1p(d["absences"])),
}


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds the chosen row-wise features. Learns nothing, so it cannot leak."""

    def __init__(self, features=()):
        self.features = features

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        for name in self.features:
            needed, calculate = CANDIDATE_FEATURES[name]
            # Skipped when G1/G2 are removed for the early-warning experiment.
            if set(needed).issubset(X.columns):
                X[name] = calculate(X)
        return X


def build_pipeline(model, features=()):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include="number")),
        ("cat", categorical, make_column_selector(dtype_exclude="number")),
    ])
    return Pipeline([("features", FeatureEngineer(tuple(features))),
                     ("pre", preprocess),
                     ("clf", model)])


def load_data(path):
    if not Path(path).is_file():
        sys.exit(f"File not found: {path}")
    df = pd.read_csv(path, sep=None, engine="python")
    missing = [c for c in EXPECTED if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns: {missing}")
    df = df[EXPECTED]
    if df[TARGET].isna().any() or not df[TARGET].between(0, 20).all():
        sys.exit("G3 must be present and between 0 and 20 in every row.")
    return df


def load_both(mat_path, por_path):
    parts = [load_data(mat_path).assign(subject="Math"),
             load_data(por_path).assign(subject="Portuguese")]
    return pd.concat(parts, ignore_index=True)


def make_target(g3):
    return pd.cut(g3, bins=[-1, 9, 14, 20], labels=LABELS).astype(str)


def group_split(X, y, groups, seed):
    """Five folds, stratified by class, with no student shared between sides."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True,
                                    random_state=seed)
    return list(splitter.split(X, y, groups))


def load_model_data(mat_path, por_path):
    """Combined data without duplicates, plus inputs, target and student IDs."""
    df = load_both(mat_path, por_path).drop_duplicates().reset_index(drop=True)
    return df, df[INPUTS], make_target(df[TARGET]), df.groupby(GROUP_KEYS).ngroup()


def make_cv(X, y, groups, repeats=5):
    """Repeated grouped, stratified folds, reused everywhere."""
    folds = []
    for repeat in range(repeats):
        folds += group_split(X, y, groups, SEED + repeat)
    return folds
