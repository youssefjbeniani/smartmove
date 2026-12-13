"""Graphiques de résultats à partir du journal expérimental."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .data import SHORT_LABELS


def confusion(model, compact=False):
    fig, ax = plt.subplots(figsize=(4.5, 3.7) if compact else (6.1, 5.1), layout="constrained")
    values = np.array(model["confusion"])
    sns.heatmap(values, cmap="Blues", vmin=0, vmax=550, annot=True, fmt="d",
                xticklabels=SHORT_LABELS, yticklabels=SHORT_LABELS, square=True,
                cbar=False, ax=ax, annot_kws={"size": 8 if compact else 10})
    ax.set(xlabel="Activité prédite", ylabel="Activité réelle", title=model["name"])
    ax.tick_params(axis="x", labelrotation=24, labelsize=8)
    ax.tick_params(axis="y", labelrotation=0, labelsize=8)
    return fig


def selection_plot(study):
    keys = sorted(study, key=int, reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    for metric, label, color in (("cv_f1", "CV groupée", "#285d8d"),
                                 ("f1_macro", "Test officiel", "#227c68")):
        axes[0].plot(keys, [study[k][metric] for k in keys], "o-", label=label, color=color)
    axes[0].set(xlabel="Variables retenues", ylabel="F1 macro")
    axes[0].legend()
    axes[1].bar(keys, [study[k]["inference_ms"] for k in keys], color="#227c68")
    axes[1].set(xlabel="Variables retenues", ylabel="Inférence du lot (ms)")
    return fig


def permutation_plot(inspection):
    rows = inspection["features"][:8][::-1]
    fig, ax = plt.subplots(figsize=(8.1, 3.7), layout="constrained")
    ax.barh([r["variable"] for r in rows], [r["mean_drop"] for r in rows],
            xerr=[r["sd_drop"] for r in rows], color="#227c68", capsize=2)
    ax.axvline(0, color="#22333b", lw=.8)
    ax.set_xlabel("Baisse du F1 macro après permutation (± 1 écart-type)")
    ax.tick_params(axis="y", labelsize=9)
    return fig
