"""Analyse exploratoire sur les fenêtres d'apprentissage."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import SHORT_LABELS
from .models import SEED

PALETTE = ["#175b9b", "#d46520", "#238273", "#8d4d99", "#af3961", "#5f6c32"]
VARIABLES = {
    "tBodyAccMag-mean()": "Acc. corps\nAmplitude moy.",
    "tBodyAccMag-std()": "Acc. corps\nAmplitude é.-t.",
    "tBodyGyroMag-mean()": "Gyro\nAmplitude moy.",
    "tBodyGyroMag-std()": "Gyro\nAmplitude é.-t.",
    "fBodyAccMag-energy()": "Acc. corps\nÉnergie FFT",
    "fBodyBodyGyroMag-energy()": "Gyro\nÉnergie FFT",
    "angle(X,gravityMean)": "Angle X\nGravité",
    "angle(Y,gravityMean)": "Angle Y\nGravité",
}


def explore(train, out=None):
    sns.set_theme(style="whitegrid", rc={"axes.spines.right": False, "axes.spines.top": False})
    X = train.X
    counts = pd.Series(train.y).value_counts().sort_index()
    selected = {name: next(c for c in X if c.endswith("__" + name)) for name in VARIABLES}
    focus = X[list(selected.values())].copy()
    focus.columns = list(VARIABLES.values())
    corr = focus.corr()
    pairs = [(a, b, float(corr.at[a, b])) for i, a in enumerate(corr) for b in corr.columns[i + 1:]]
    pairs.sort(key=lambda row: abs(row[2]), reverse=True)
    figures = {}

    fig, ax = plt.subplots(figsize=(8.5, 3.65), layout="constrained")
    bars = ax.bar(SHORT_LABELS, counts, color=PALETTE)
    ax.bar_label(bars, padding=4, fontsize=10)
    ax.set(ylim=(0, 1550), ylabel="Fenêtres", title="Activités dans l’apprentissage")
    figures["distribution"] = fig

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.55), layout="constrained")
    for ax, name in zip(axes.flat, ("tBodyAccMag-mean()", "tBodyGyroMag-std()",
                                  "angle(X,gravityMean)", "angle(Y,gravityMean)")):
        values = [X.loc[train.y == label, selected[name]] for label in range(1, 7)]
        boxes = ax.boxplot(values, tick_labels=SHORT_LABELS, showfliers=False, patch_artist=True)
        for box, color in zip(boxes["boxes"], PALETTE):
            box.set(facecolor=color, alpha=.72)
        for median in boxes["medians"]:
            median.set(color="#101828", linewidth=1.2)
        ax.set_title(name)
        ax.tick_params(axis="x", labelsize=8, rotation=10)
    figures["variables"] = fig

    fig, ax = plt.subplots(figsize=(8.8, 6.1), layout="constrained")
    sns.heatmap(corr, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f", cmap="vlag",
                square=True, ax=ax, annot_kws={"size": 8}, cbar_kws={"shrink": .78})
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    figures["correlation"] = fig

    pca = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=SEED))
    with threadpool_limits(limits=1):
        coordinates = pca.fit_transform(X)
    explained = pca[-1].explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    for label, (name, color) in enumerate(zip(SHORT_LABELS, PALETTE), 1):
        x, y = coordinates[train.y == label].T
        ax.scatter(x, y, s=8, color=color, alpha=.32, linewidths=0, label=name)
    ax.set(xlabel=f"CP1 ({explained[0]:.1%})", ylabel=f"CP2 ({explained[1]:.1%})")
    ax.legend(ncols=3, loc="upper right", frameon=True, markerscale=2, fontsize=9)
    figures["pca"] = fig

    if out is not None:
        path = Path(out)
        path.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            figure.savefig(path / f"{name}.png", dpi=150, facecolor="white")
    evidence = {
        "explained": explained.tolist(), "pca_centers": {
            name: coordinates[train.y == label].mean(axis=0).tolist()
            for label, name in enumerate(SHORT_LABELS, 1)
        },
        "correlations": pairs[:6], "n_original_duplicates": len(X.columns) -
        len({column.split("__", 1)[1] for column in X}),
        "missing": int(X.isna().sum().sum()), "constant": int((X.nunique() == 1).sum()),
        "min": float(X.min().min()), "max": float(X.max().max()),
        "medians": {name: [float(X.loc[train.y == label, col].median()) for label in range(1, 7)]
                    for name, col in selected.items()},
    }
    return evidence, figures
