"""Métriques, mesures de durée et inspection sur les sujets de test."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from threadpoolctl import threadpool_limits

from .data import LABELS
from .models import SEED


def macro_f1(y, predictions):
    return f1_score(y, predictions, labels=list(LABELS), average="macro", zero_division=0)


def evaluate(model, train, test):
    """Même machine, un thread, ajustement unique et cinq prédictions du lot."""
    with threadpool_limits(limits=1):
        start = perf_counter()
        model.fit(train.X, train.y)
        fit_s = perf_counter() - start
        predictions = model.predict(test.X)  # chauffe le chemin d'inférence
        durations = []
        for _ in range(5):
            start = perf_counter()
            model.predict(test.X)
            durations.append(perf_counter() - start)
    labels = list(LABELS)
    metrics = {
        "accuracy": accuracy_score(test.y, predictions),
        "precision_macro": precision_score(test.y, predictions, labels=labels,
                                           average="macro", zero_division=0),
        "recall_macro": recall_score(test.y, predictions, labels=labels,
                                     average="macro", zero_division=0),
        "f1_macro": macro_f1(test.y, predictions),
        "fit_s": fit_s,
        "inference_ms": float(np.median(durations) * 1000),
        "confusion": confusion_matrix(test.y, predictions, labels=labels).tolist(),
        "per_class": classification_report(test.y, predictions, labels=labels, target_names=LABELS.values(),
                                           output_dict=True, zero_division=0),
    }
    return metrics, predictions


def family(column):
    name = column.split("__", 1)[1]
    if name.startswith("angle("):
        return "Angles"
    if "Gyro" in name:
        return "Gyroscope"
    return "Accéléromètre"


def inspect_winner(model, train, test, predictions):
    """Présélection ANOVA sur train, puis permutations descriptives sur test."""
    rng = np.random.default_rng(SEED)
    # Tirage stratifié avec une taille identique par classe.
    sampled = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(test.y == label), size=150, replace=False)
        for label in LABELS
    ]))
    X = test.X.iloc[sampled].copy()
    y = test.y[sampled]
    scores, _ = f_classif(train.X, train.y)
    candidates = np.argsort(np.nan_to_num(scores, nan=-np.inf), kind="stable")[-16:][::-1]
    groups = {name: [column for column in X if family(column) == name]
              for name in ("Accéléromètre", "Gyroscope", "Angles")}
    repeats = 5
    permutations = [rng.permutation(len(X)) for _ in range(repeats)]
    with threadpool_limits(limits=1):
        baseline = macro_f1(y, model.predict(X))

        def drops(columns):
            result = []
            values = X[columns].to_numpy()
            for order in permutations:
                modified = X.copy()
                modified[columns] = values[order]
                result.append(baseline - macro_f1(y, model.predict(modified)))
            return {"mean_drop": float(np.mean(result)), "sd_drop": float(np.std(result, ddof=1))}

        individual = [{"variable": X.columns[i], **drops([X.columns[i]])} for i in candidates]
        grouped = [{"family": name, "n_features": len(columns), **drops(columns)}
                   for name, columns in groups.items()]

    # Un exemple de chacun des six types d'erreur les plus fréquents.
    mistakes = pd.DataFrame({
        "row": np.arange(1, len(test.y) + 1), "subject": test.subjects,
        "actual": test.y, "predicted": predictions,
    }).query("actual != predicted")
    pairs = mistakes.groupby(["actual", "predicted"]).size().sort_values(ascending=False)
    diagnostic = [c for c in X if c.endswith(("tBodyAccMag-mean()", "angle(Y,gravityMean)"))]
    examples = []
    for (actual, predicted), count in pairs.head(6).items():
        case = mistakes[(mistakes.actual == actual) & (mistakes.predicted == predicted)].iloc[0]
        row = int(case["row"])
        examples.append({"row": row, "subject": int(case["subject"]), "actual": int(actual),
                         "predicted": int(predicted), "pair_count": int(count),
                         "values": test.X.iloc[row - 1][diagnostic].to_dict()})
    return {"baseline_f1": baseline, "n_rows": len(X), "repeats": repeats,
            "features": sorted(individual, key=lambda item: item["mean_drop"], reverse=True),
            "families": grouped, "examples": examples}
