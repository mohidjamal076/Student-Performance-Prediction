"""Candidate models, feature selection, tuning and model choice."""
import json
import time
from contextlib import contextmanager

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, ParameterGrid,
                                     RandomizedSearchCV, cross_validate)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ml.preprocessing import CANDIDATE_FEATURES, SEED, build_pipeline


# Set to False to keep only the default Logistic Regression.
TUNE_LOGISTIC = False
# Use ["balanced"] to protect recall on the Poor class while tuning.
LR_CLASS_WEIGHTS = [None, "balanced"]


# A feature is kept only if it raises the mean CV macro F1 (over the five
# models) by at least this much.
MIN_GAIN = 0.002


# If two models are this close in CV macro F1, the simpler one wins.
TOLERANCE = 0.01
# 1 = simplest
COMPLEXITY = {"Logistic Regression": 1, "Decision Tree": 2, "KNN": 3,
              "SVM": 4, "Random Forest": 5}


@contextmanager
def progress(label, total):
    """Live progress bar that counts the model fits joblib has finished."""
    original = joblib.parallel.BatchCompletionCallBack
    start, done = time.time(), 0

    def show():
        filled = int(25 * done / total)
        spent = time.time() - start
        left = f"~{spent / done * (total - done):.0f}s left" if done else ""
        print(f"\r    {label:20s} [{'#' * filled}{'.' * (25 - filled)}] "
              f"{done}/{total} fits  {spent:.0f}s  {left:14s}",
              end="", flush=True)

    class Callback(original):
        def __call__(self, *args, **kwargs):
            nonlocal done
            done = min(done + self.batch_size, total)
            show()
            return super().__call__(*args, **kwargs)

    joblib.parallel.BatchCompletionCallBack = Callback
    show()
    try:
        yield
    finally:
        joblib.parallel.BatchCompletionCallBack = original
        print()


def get_models():
    """The five required models, with near-default settings."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=5000, class_weight="balanced"),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", random_state=SEED),
        # Calibration gives probabilities that agree with the predicted class.
        # Its inner folds are not grouped, but they only ever see training rows.
        "SVM": CalibratedClassifierCV(
            SVC(class_weight="balanced"), cv=5, ensemble=False),
    }


def get_searches(cv, quick, features):
    scalers = [StandardScaler(), MinMaxScaler()]
    models = get_models()
    common = dict(scoring="f1_macro", cv=cv, n_jobs=-1)
    # Newer scikit-learn versions call this setting alpha (1 / C).
    strength = ("clf__alpha" if "alpha" in LogisticRegression().get_params()
                else "clf__C")
    searches = {
        "Logistic Regression": GridSearchCV(
            build_pipeline(models["Logistic Regression"], features), {
                "pre__num__scale": scalers,
                strength: np.logspace(-3, 3, 13),
                "clf__class_weight": LR_CLASS_WEIGHTS,
            }, **common),
        "KNN": GridSearchCV(build_pipeline(models["KNN"], features), {
            "pre__num__scale": scalers,
            "clf__n_neighbors": [3, 5, 7, 11, 15, 21, 31],
            "clf__weights": ["uniform", "distance"],
            "clf__metric": ["euclidean", "manhattan"],
        }, **common),
        "SVM": RandomizedSearchCV(build_pipeline(models["SVM"], features), {
            "pre__num__scale": scalers,
            "clf__estimator__C": np.logspace(-2, 3, 30),
            "clf__estimator__gamma": ["scale", 0.001, 0.003, 0.01, 0.03, 0.1],
            "clf__estimator__kernel": ["rbf", "linear"],
        }, n_iter=4 if quick else 40, random_state=SEED, **common),
        "Random Forest": RandomizedSearchCV(
            build_pipeline(models["Random Forest"], features), {
                "clf__n_estimators": [100, 200, 400],
                "clf__max_depth": [None, 4, 6, 10, 16],
                "clf__min_samples_split": [2, 5, 10, 20],
                "clf__min_samples_leaf": [1, 2, 4, 8],
                "clf__max_features": ["sqrt", 0.3, 0.6],
            }, n_iter=3 if quick else 30, random_state=SEED, **common),
    }
    if not TUNE_LOGISTIC:
        del searches["Logistic Regression"]
    return searches


def cv_scores(pipe, X, y, cv):
    res = cross_validate(pipe, X, y, cv=cv, scoring="f1_macro",
                         return_train_score=True, n_jobs=-1)
    return {"cv_macro_f1": res["test_score"].mean(),
            "cv_std": res["test_score"].std(),
            "train_macro_f1": res["train_score"].mean()}


def select_features(X, y, cv, reports):
    """Forward selection: repeatedly add the feature that helps most."""
    def evaluate(features, label):
        with progress(label, len(cv) * len(get_models())):
            scores = {name: cv_scores(build_pipeline(model, features),
                                      X, y, cv)["cv_macro_f1"]
                      for name, model in get_models().items()}
        return float(np.mean(list(scores.values()))), scores

    chosen, remaining = [], list(CANDIDATE_FEATURES)
    best, scores = evaluate(chosen, "no new features")
    rows = [{"step": 0, "tried": "none", "mean_cv_f1": best, "gain": 0.0,
             "kept": True, **scores}]
    step = 0
    while remaining:
        step += 1
        trials = {f: evaluate(chosen + [f], f"+ {f}") for f in remaining}
        winner = max(trials, key=lambda f: trials[f][0])
        keep = trials[winner][0] - best >= MIN_GAIN
        for feature, (mean, scores) in trials.items():
            rows.append({"step": step, "tried": feature, "mean_cv_f1": mean,
                         "gain": mean - best,
                         "kept": keep and feature == winner, **scores})
        if not keep:
            break
        print(f"    keep {winner}: mean F1 {best:.3f} -> {trials[winner][0]:.3f}")
        best = trials[winner][0]
        chosen.append(winner)
        remaining.remove(winner)
    pd.DataFrame(rows).to_csv(reports / "feature_selection.csv", index=False)
    print(f"    Engineered features used: {', '.join(chosen) or 'none'}")
    return chosen


def train_models(X_train, y_train, cv, features):
    """Cross-validate and fit the five models with near-default settings."""
    candidates = {}  # (algorithm, variant) -> (pipeline, cv scores)
    for name, model in get_models().items():
        pipe = build_pipeline(model, features)
        with progress(name, len(cv)):
            scores = cv_scores(pipe, X_train, y_train, cv)
        candidates[(name, "original")] = (pipe.fit(X_train, y_train), scores)
        print(f"    {'':20s} CV macro F1 = {scores['cv_macro_f1']:.3f}")
    return candidates


def tune_models(candidates, X_train, y_train, cv, quick, features):
    """Tune, add the tuned models to candidates, return (table, best params)."""
    tuning_rows, best_params = [], {}
    for name, search in get_searches(cv, quick, features).items():
        if hasattr(search, "param_grid"):
            n_settings = len(ParameterGrid(search.param_grid))
        else:
            n_settings = search.n_iter
        with progress(name, n_settings * len(cv)):
            search.fit(X_train, y_train)
        best = search.best_estimator_
        scores = cv_scores(best, X_train, y_train, cv)
        candidates[(name, "tuned")] = (best, scores)
        params = {k: (type(v).__name__ if hasattr(v, "fit") else
                      v.item() if isinstance(v, np.generic) else v)
                  for k, v in search.best_params_.items()}
        best_params[name] = params
        before = candidates[(name, "original")][1]["cv_macro_f1"]
        after = scores["cv_macro_f1"]
        tuning_rows.append({"model": name, "original_cv_f1": before,
                            "tuned_cv_f1": after, "change": after - before,
                            "best_params": json.dumps(params)})
        print(f"    {'':20s} CV macro F1: {before:.3f} -> {after:.3f}")
    return pd.DataFrame(tuning_rows), best_params


def select_model(candidates):
    """Simplest model within TOLERANCE of the best CV score (CV only)."""
    top = max(s["cv_macro_f1"] for _, s in candidates.values())
    close = [k for k, (_, s) in candidates.items()
             if s["cv_macro_f1"] >= top - TOLERANCE]
    chosen = min(close, key=lambda k: (COMPLEXITY[k[0]],
                                       -candidates[k][1]["cv_macro_f1"]))
    return chosen, top
