"""Définition des pipelines et des grilles de recherche."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
FOLDS = 5
FEATURE_COUNTS = (561, 100, 50, 20)
MODEL_NAMES = {
    "knn": "KNN", "logistic": "Régression logistique", "forest": "Random Forest",
    "svm_linear": "SVM linéaire", "svm_rbf": "SVM RBF",
}


def pipelines():
    """Les coefficients et les statistiques restent propres à chaque pli."""
    return {
        "knn": (
            _pipeline(KNeighborsClassifier(metric="euclidean", n_jobs=1)),
            {"scale": [StandardScaler(), "passthrough"], "model__n_neighbors": [3, 7, 15]},
        ),
        "logistic": (
            _pipeline(LogisticRegression(solver="lbfgs", max_iter=2000, random_state=SEED)),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "forest": (
            _pipeline(RandomForestClassifier(random_state=SEED, n_jobs=1), scale="passthrough"),
            {"model__n_estimators": [80, 160], "model__max_depth": [12, None]},
        ),
        "svm_linear": (
            _pipeline(SVC(kernel="linear", cache_size=200, random_state=SEED)),
            {"model__C": [0.01, 0.1, 1.0]},
        ),
        "svm_rbf": (
            _pipeline(SVC(kernel="rbf", cache_size=200, random_state=SEED)),
            {"model__C": [1.0, 10.0, 30.0], "model__gamma": ["scale", 0.0005, 0.005]},
        ),
    }


def _pipeline(classifier, scale=None):
    return Pipeline([
        ("select", "passthrough"),
        ("scale", StandardScaler() if scale is None else scale),
        ("model", classifier),
    ])


def feature_selector(count):
    return "passthrough" if count == 561 else SelectKBest(score_func=f_classif, k=count)
