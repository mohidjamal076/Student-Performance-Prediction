"""Exploratory data analysis: text report and figures."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ml.preprocessing import GROUP_KEYS, LABELS, TARGET, make_target


def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close("all")


def run_eda(df, reports, figures):
    numeric = df.select_dtypes("number").columns.tolist()
    categorical = [c for c in df.columns if c not in numeric]
    target = make_target(df[TARGET])

    lines = [
        f"Rows: {len(df)}   Columns: {df.shape[1]}",
        f"Column names: {', '.join(df.columns)}",
        f"Numerical: {', '.join(numeric)}",
        f"Categorical: {', '.join(categorical)}",
        f"Missing values: {int(df.isna().sum().sum())}",
        f"Duplicate rows: {int(df.duplicated().sum())}",
        "",
        "Consistency checks",
        f"  G3 = 0: {int((df.G3 == 0).sum())} rows",
        f"  G3 = 0 with zero absences: "
        f"{int(((df.G3 == 0) & (df.absences == 0)).sum())} rows",
        f"  Negative absences: {int((df.absences < 0).sum())}",
        f"  Age outside 15-22: {int((~df.age.between(15, 22)).sum())}",
        "",
        "Target classes",
        target.value_counts().reindex(LABELS).to_string(),
        "",
        "Rows and mean G3 by subject",
        df.groupby("subject")[TARGET].agg(["count", "mean", "std"]).round(2)
        .to_string(),
        "",
        "Target classes by subject",
        pd.crosstab(df.subject, target)[LABELS].to_string(),
        "",
        f"Unique students (matched on background columns): "
        f"{df.groupby(GROUP_KEYS).ngroups}",
        f"Students appearing in both subjects: "
        f"{int((df.groupby(GROUP_KEYS).subject.nunique() == 2).sum())}",
        "",
        "Correlation with G3",
        df[numeric].corr()[TARGET].drop(TARGET).sort_values(ascending=False)
        .round(3).to_string(),
        "",
        "Numerical summary",
        df[numeric].describe().T.round(2).to_string(),
        "",
        "Categorical summary",
        df[categorical].describe().T.to_string(),
    ]
    (reports / "eda_report.txt").write_text("\n".join(lines), encoding="utf-8")

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x=TARGET, hue="subject", discrete=True,
                 multiple="dodge", shrink=0.8)
    plt.title("Distribution of final grades (G3)")
    savefig(figures / "01_grade_distribution.png")

    df[numeric].hist(figsize=(14, 12), bins=15)
    savefig(figures / "02_numerical_distributions.png")

    plt.figure(figsize=(14, 11))
    sns.heatmap(df[numeric].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, annot_kws={"size": 7})
    plt.title("Correlation heatmap")
    savefig(figures / "03_correlation_heatmap.png")

    plt.figure(figsize=(6, 4))
    sns.countplot(x=target, order=LABELS, hue=df.subject)
    plt.title("Performance categories")
    savefig(figures / "04_category_distribution.png")

    plt.figure(figsize=(7, 5))
    sns.boxplot(x=df.studytime, y=df[TARGET])
    plt.title("Study time (1: <2h, 4: >10h) vs final grade")
    savefig(figures / "05_studytime_vs_grade.png")

    plt.figure(figsize=(7, 5))
    sns.scatterplot(x=df.absences, y=df[TARGET], alpha=0.5)
    plt.title("Absences vs final grade")
    savefig(figures / "06_absences_vs_grade.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col in zip(axes, ["G1", "G2"]):
        sns.regplot(x=df[col], y=df[TARGET], ax=ax, scatter_kws={"alpha": 0.4})
        ax.set_title(f"{col} vs G3")
    savefig(figures / "07_previous_grades_vs_final.png")
