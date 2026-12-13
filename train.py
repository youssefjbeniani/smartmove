"""Entraîne SmartMove et écrit les résultats et le bundle d'inférence."""

import argparse
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.base import clone
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate
from threadpoolctl import threadpool_limits

from smartmove.data import ARTIFACTS, DATA, LABELS, load_split
from smartmove.evaluation import evaluate, family, inspect_winner, macro_f1
from smartmove.models import FEATURE_COUNTS, FOLDS, MODEL_NAMES, SEED, feature_selector, pipelines


def clean(params):
    return {k: type(v).__name__ if hasattr(v, "fit") else v for k, v in params.items()}


def run(source, out, jobs):
    train = load_split("train", source)
    folds = GroupKFold(n_splits=FOLDS)
    splits = list(folds.split(train.X, train.y, train.subjects))
    split_log = []
    for fit, valid in splits:
        assert set(train.subjects[fit]).isdisjoint(train.subjects[valid])
        split_log.append({"train_subjects": sorted(set(train.subjects[fit].tolist())),
                          "validation_subjects": sorted(set(train.subjects[valid].tolist())),
                          "train_rows": len(fit), "validation_rows": len(valid)})
    scorer = make_scorer(macro_f1)
    candidates = {}
    with parallel_config(backend="loky", inner_max_num_threads=1), threadpool_limits(limits=1):
        for key, (template, grid) in pipelines().items():
            start = perf_counter()
            search = GridSearchCV(template, grid, scoring=scorer, cv=folds, n_jobs=jobs,
                                  refit=False, error_score="raise")
            search.fit(train.X, train.y, groups=train.subjects)
            configurations = []
            for i, params in enumerate(search.cv_results_["params"]):
                configurations.append({
                    "params": clean(params), "mean": float(search.cv_results_["mean_test_score"][i]),
                    "std": float(search.cv_results_["std_test_score"][i]),
                    "folds": [float(search.cv_results_[f"split{j}_test_score"][i]) for j in range(FOLDS)],
                })
            candidates[key] = {"name": MODEL_NAMES[key], "cv_f1": float(search.best_score_),
                               "params": clean(search.best_params_), "grid": configurations,
                               "search_s": perf_counter() - start,
                               "pipeline": clone(template).set_params(**search.best_params_)}
            print(f"{MODEL_NAMES[key]} CV : {search.best_score_:.5f}", flush=True)

        winner = max(candidates, key=lambda key: candidates[key]["cv_f1"])
        reference = candidates[winner]["pipeline"]
        selection = {}
        for k in FEATURE_COUNTS:
            reduced = clone(reference).set_params(select=feature_selector(k))
            scores = cross_validate(reduced, train.X, train.y, groups=train.subjects,
                                    cv=folds, scoring=scorer, n_jobs=jobs, error_score="raise")
            selection[k] = {"cv_f1": float(scores["test_score"].mean()),
                            "cv_std": float(scores["test_score"].std()),
                            "cv_folds": scores["test_score"].tolist()}
            print(f"Sélection {k} CV : {selection[k]['cv_f1']:.5f}", flush=True)

    print(f"Protocole fixé. Ouverture du test officiel. Modèle retenu : {MODEL_NAMES[winner]}.",
          flush=True)
    test = load_split("test", source)
    if not set(train.subjects).isdisjoint(test.subjects):
        raise ValueError("Chevauchement des participants entre train et test.")
    if not train.X.columns.equals(test.X.columns):
        raise ValueError("Schémas d’apprentissage et de test différents.")

    fitted = {}
    all_predictions = pd.DataFrame({"row": np.arange(1, len(test.y) + 1),
                                    "subject": test.subjects, "actual": test.y})
    for key, candidate in candidates.items():
        model = candidate.pop("pipeline")
        metrics, predictions = evaluate(model, train, test)
        candidate.update(metrics)
        fitted[key] = model
        all_predictions[key] = predictions
        print(f"{MODEL_NAMES[key]} test : {metrics['f1_macro']:.5f}", flush=True)

    for k, reduced in selection.items():
        if k == 561:
            metrics = candidates[winner]
            columns = train.X.columns.tolist()
        else:
            model = clone(fitted[winner]).set_params(select=feature_selector(k))
            metrics, _ = evaluate(model, train, test)
            columns = train.X.columns[model.named_steps["select"].get_support()].tolist()
        reduced.update({key: metrics[key] for key in ("f1_macro", "fit_s", "inference_ms")})
        reduced["families"] = {name: sum(family(col) == name for col in columns)
                               for name in ("Accéléromètre", "Gyroscope", "Angles")}
        reduced["columns"] = columns

    winner_model = fitted[winner]
    inspection = inspect_winner(winner_model, train, test, all_predictions[winner].to_numpy())
    mdi = fitted["forest"].named_steps["model"].feature_importances_
    forest_importance = [{"variable": train.X.columns[i], "importance": float(mdi[i])}
                         for i in np.argsort(mdi)[-12:][::-1]]
    libraries = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl",
                 "matplotlib", "seaborn", "streamlit", "nbformat", "nbclient", "ipykernel")
    results = {"seed": SEED, "folds": split_log, "winner": winner, "models": candidates,
               "svm_choice": max(("svm_linear", "svm_rbf"), key=lambda k: candidates[k]["cv_f1"]),
               "selection": selection, "inspection": inspection,
               "forest_importance": forest_importance,
               "train_subjects": sorted(set(train.subjects.tolist())),
               "test_subjects": sorted(set(test.subjects.tolist())),
               "train_counts": {label: int((train.y == label).sum()) for label in LABELS},
               "test_counts": {label: int((test.y == label).sum()) for label in LABELS},
               "versions": {name: version(name) for name in libraries},
               "machine": {"os": platform.platform(), "python": platform.python_version(),
                           "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
                           "logical_cpu": os.cpu_count(), "cv_jobs": jobs, "benchmark_threads": 1}}

    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_model, out / "pipeline.joblib", compress=3)
    all_predictions.to_csv(out / "predictions_test.csv", index=False)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    schema = {"features": train.X.columns.tolist(), "model": MODEL_NAMES[winner]}
    (out / "schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    demo_indices = [int(np.flatnonzero(test.y == label)[0]) for label in LABELS]
    test.X.iloc[demo_indices].to_csv(out / "exemples.csv", index=False)
    demo = [{"row": i + 1, "subject": int(test.subjects[i]), "label": int(test.y[i])}
            for i in demo_indices]
    (out / "exemples.json").write_text(json.dumps(demo, indent=2), encoding="utf-8")
    print(f"Résultats enregistrés dans {out}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.data, args.out, args.jobs)
