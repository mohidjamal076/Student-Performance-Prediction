"""Train, tune, select, evaluate and save. Run from the project folder:

    python -m ml.train            (full run)
    python -m ml.train --quick    (fast trial)
"""
import argparse
import json
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix

from ml.eda import run_eda
from ml.evaluate import evaluate_all, test_metrics
from ml.model_selection import (cv_scores, select_features, select_model,
                                train_models, tune_models)
from ml.preprocessing import (LABELS, SEED, SUBJECTS, build_pipeline,
                              group_split, load_both, load_model_data, make_cv)


MODEL_VERSION = "4.0.0"


def feature_info(X):
    info = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            info[col] = {"type": "number", "min": float(X[col].min()),
                         "max": float(X[col].max())}
        else:
            info[col] = {"type": "category",
                         "values": sorted(X[col].dropna().unique().tolist())}
    return info


def verify_saved_model(model_path, sample, expected, root):
    """Load the model in a NEW Python process and compare predictions."""
    sample_path = root / "models" / "_sample.csv"
    sample.to_csv(sample_path, index=False)
    code = (
        "import sys, json, joblib, pandas as pd\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "m = joblib.load(sys.argv[2])\n"
        "print(json.dumps(m.predict(pd.read_csv(sys.argv[3])).tolist()))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(Path(__file__).resolve().parents[1]),
         str(model_path), str(sample_path)],
        capture_output=True, text=True)
    sample_path.unlink()
    if out.returncode != 0:
        raise RuntimeError(f"Saved model failed to load:\n{out.stderr}")
    if json.loads(out.stdout.strip().splitlines()[-1]) != list(expected):
        raise RuntimeError("Reloaded model gives different predictions.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", default="data/student-mat.csv")
    parser.add_argument("--por", default="data/student-por.csv")
    parser.add_argument("--out", default=".")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    root = Path(args.out).resolve()
    models_dir, reports = root / "models", root / "reports"
    figures = reports / "figures"
    for folder in (models_dir, figures):
        folder.mkdir(parents=True, exist_ok=True)

    print("1/8 Loading both subjects and running EDA")
    df = load_both(args.mat, args.por)
    run_eda(df, reports, figures)
    # Exact duplicates are removed BEFORE splitting so none sits on both sides.
    n_dupes = int(df.duplicated().sum())
    df, X, y, groups = load_model_data(args.mat, args.por)

    print("2/8 Splitting about 80/20 (stratified, grouped by student)")
    train_idx, test_idx = group_split(X, y, groups, SEED)[0]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    g_train, g_test = groups.iloc[train_idx], groups.iloc[test_idx]
    group_info = df.iloc[test_idx][["sex", "school"]]
    assert not set(g_train) & set(g_test), "A student is in both train and test"

    # Grouped cross-validation, repeated with different shuffles. The folds are
    # fixed here and reused everywhere, including tuning.
    cv = make_cv(X_train, y_train, g_train, 1 if args.quick else 5)
    for fit_idx, val_idx in cv:
        assert not set(g_train.iloc[fit_idx]) & set(g_train.iloc[val_idx])

    print("3/8 Testing the proposed features (training data only)")
    features = select_features(X_train, y_train, cv, reports)

    print("4/8 Cross-validating baseline and five models (training data only)")
    baseline = cv_scores(
        build_pipeline(DummyClassifier(strategy="most_frequent")),
        X_train, y_train, cv)
    candidates = train_models(X_train, y_train, cv, features)

    print("5/8 Tuning models")
    tuning, best_params = tune_models(candidates, X_train, y_train, cv,
                                      args.quick, features)
    tuning.to_csv(reports / "tuning_results.csv", index=False)

    print("6/8 Selecting the model (cross-validation only)")
    chosen, top = select_model(candidates)
    best_pipe, best_cv = candidates[chosen]
    print(f"    Selected: {chosen[0]} ({chosen[1]})")

    # Same model without earlier grades: the harder early-warning problem.
    early = cv_scores(clone(best_pipe), X_train.drop(columns=["G1", "G2"]),
                      y_train, cv)

    print("7/8 Final evaluation on the test set")
    by_subject = evaluate_all(
        candidates, chosen, top, baseline, early,
        (X, X_train, X_test, y_test, g_train, g_test, group_info), features,
        n_dupes, reports, figures, args.quick)
    pred = best_pipe.predict(X_test)

    print("8/8 Saving and verifying the model")
    model_path = models_dir / "best_model.joblib"
    joblib.dump(best_pipe, model_path)
    verify_saved_model(model_path, X_test.head(10),
                       best_pipe.predict(X_test.head(10)), root)

    chosen_metrics = test_metrics(best_pipe, X_test, y_test)
    metadata = {
        "model_name": chosen[0],
        "variant": chosen[1],
        "model_version": MODEL_VERSION,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "n_input_features": X.shape[1],
        "engineered_features": features,
        "categories": LABELS,
        "probability_column_order": best_pipe.classes_.tolist(),
        "best_params": best_params.get(chosen[0], {}) if chosen[1] == "tuned"
                       else {},
        "test_metrics": chosen_metrics,
        "test_metrics_by_subject": by_subject,
        "subjects": SUBJECTS,
        "split_method": "StratifiedGroupKFold, grouped by matched student",
        "confusion_matrix": confusion_matrix(y_test, pred,
                                             labels=LABELS).tolist(),
        "cv_metrics": best_cv,
        "features": feature_info(X_train),
        "versions": {"scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__,
                     "joblib": joblib.__version__},
    }
    (models_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=float), encoding="utf-8")

    print("\nDone. Test results for the selected model:")
    for key, value in chosen_metrics.items():
        print(f"    {key:16s} {value:.3f}")
    for subject, metrics in by_subject.items():
        print(f"    macro F1, {subject}: {metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
