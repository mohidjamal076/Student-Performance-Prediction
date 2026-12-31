"""Test-set evaluation, reports, plots and feature importance."""
import time

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)

from ml.eda import savefig
from ml.model_selection import TOLERANCE
from ml.preprocessing import INPUTS, LABELS, SEED, SUBJECTS


def test_metrics(pipe, X, y):
    pred = pipe.predict(X)
    macro = dict(labels=LABELS, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_precision": precision_score(y, pred, **macro),
        "macro_recall": recall_score(y, pred, **macro),
        "macro_f1": f1_score(y, pred, **macro),
        "weighted_f1": f1_score(y, pred, labels=LABELS, average="weighted",
                                zero_division=0),
        "poor_recall": recall_score(y, pred, labels=["Poor"], average="macro",
                                    zero_division=0),
    }


def latency_ms(pipe, row, repeats=30):
    start = time.perf_counter()
    for _ in range(repeats):
        pipe.predict_proba(row)
    return (time.perf_counter() - start) / repeats * 1000


def evaluate_all(candidates, chosen, top, baseline, early, data, features,
                 n_dupes, reports, figures, quick):
    """Write all reports. Returns the test metrics by subject."""
    X, X_train, X_test, y_test, g_train, g_test, group_info = data
    best_pipe, best_cv = candidates[chosen]
    rows, report = [], [
        "MODEL EVALUATION",
        f"Train rows: {len(X_train)}   Test rows: {len(X_test)}   "
        f"Duplicates removed: {n_dupes}",
        f"Train students: {g_train.nunique()}   Test students: "
        f"{g_test.nunique()}   Shared: 0",
        "Split and cross-validation: StratifiedGroupKFold",
        f"Model inputs ({len(INPUTS)}): {', '.join(INPUTS)}",
        f"Engineered features kept: {', '.join(features) or 'none'}",
        "Features and tuning were chosen on the same folds, so CV scores are "
        "slightly optimistic.",
        "Test classes by subject",
        pd.crosstab(X_test.subject, y_test).reindex(
            columns=LABELS, fill_value=0).to_string(),
        f"Baseline (always majority) CV macro F1: {baseline['cv_macro_f1']:.3f}",
        f"Selected: {chosen[0]} ({chosen[1]}), the simplest model within "
        f"{TOLERANCE} of the best CV macro F1 ({top:.3f})",
        f"Selected model CV macro F1 with G1/G2: {best_cv['cv_macro_f1']:.3f}, "
        f"without: {early['cv_macro_f1']:.3f}",
        "Tuned CV scores are slightly optimistic (same folds used to tune).",
    ]
    for (name, variant), (pipe, scores) in candidates.items():
        metrics = test_metrics(pipe, X_test, y_test)
        rows.append({"model": name, "variant": variant, **scores,
                     **{f"test_{k}": v for k, v in metrics.items()},
                     "latency_ms": latency_ms(pipe, X_test.iloc[[0]]),
                     "selected": (name, variant) == chosen})
        pred = pipe.predict(X_test)
        for subject in SUBJECTS:
            mask = (X_test.subject == subject).to_numpy()
            rows[-1][f"test_macro_f1_{subject.lower()}"] = f1_score(
                y_test[mask], pred[mask], labels=LABELS, average="macro",
                zero_division=0)
        report += ["", "=" * 60, f"{name} ({variant})",
                   classification_report(y_test, pred, labels=LABELS,
                                         zero_division=0),
                   "Confusion matrix (rows = actual, columns = predicted)",
                   pd.DataFrame(confusion_matrix(y_test, pred, labels=LABELS),
                                index=LABELS, columns=LABELS).to_string()]
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, labels=LABELS, cmap="Blues", colorbar=False)
        plt.grid(False)
        plt.title(f"{name} ({variant})")
        savefig(figures / f"cm_{name.lower().replace(' ', '_')}_{variant}.png")

    table = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
    table.to_csv(reports / "model_comparison.csv", index=False)

    pred = best_pipe.predict(X_test)
    by_subject = {}
    report += ["", "=" * 60, "SELECTED MODEL BY SUBJECT (test set)"]
    for subject in SUBJECTS:
        mask = (X_test.subject == subject).to_numpy()
        by_subject[subject] = test_metrics(best_pipe, X_test[mask],
                                           y_test[mask])
        report += ["", f"{subject} (n={mask.sum()})",
                   classification_report(y_test[mask], pred[mask],
                                         labels=LABELS, zero_division=0)]
    report += ["Selected model accuracy by group (test set)"]
    for col in ["sex", "school"]:  # not model inputs; used only to check results
        for value in sorted(group_info[col].unique()):
            mask = (group_info[col] == value).to_numpy()
            report.append(f"  {col}={value}: "
                          f"{accuracy_score(y_test[mask], pred[mask]):.3f} "
                          f"(n={mask.sum()})")
    (reports / "evaluation_report.txt").write_text("\n".join(report),
                                                   encoding="utf-8")

    print("    Computing feature importance...", flush=True)
    imp = permutation_importance(best_pipe, X_test, y_test, scoring="f1_macro",
                                 n_repeats=5 if quick else 20,
                                 random_state=SEED, n_jobs=-1)
    pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean,
                  "std": imp.importances_std}
                 ).sort_values("importance", ascending=False
                               ).to_csv(reports / "feature_importance.csv",
                                        index=False)

    plot = table.assign(label=table.model + " (" + table.variant + ")")
    plot.plot.barh(x="label", y=["cv_macro_f1", "test_macro_f1"],
                   figsize=(10, 6))
    plt.gca().invert_yaxis()
    plt.xlim(0, 1)
    plt.ylabel("")
    savefig(figures / "model_comparison.png")
    return by_subject
