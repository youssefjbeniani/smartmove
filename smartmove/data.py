"""Lecture de la séparation officielle et contrôle des entrées d'inférence."""

import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "uci_har_features.zip"
ARTIFACTS = ROOT / "artifacts"
LABELS = {
    1: "Marcher", 2: "Monter un escalier", 3: "Descendre un escalier",
    4: "Être assis", 5: "Être debout", 6: "Être allongé",
}
SHORT_LABELS = ["Marche", "Montée", "Descente", "Assis", "Debout", "Allongé"]


@dataclass
class Split:
    X: pd.DataFrame
    y: np.ndarray
    subjects: np.ndarray


def load_split(name, source=DATA):
    """Accepte l'archive officielle, l'archive compacte ou un dossier extrait."""
    if name not in {"train", "test"}:
        raise ValueError("Partition attendue : train ou test.")
    source = Path(source)
    expected_labels = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
                       "SITTING", "STANDING", "LAYING"]
    paths = ["features.txt", "activity_labels.txt", f"{name}/X_{name}.txt",
             f"{name}/y_{name}.txt", f"{name}/subject_{name}.txt"]
    if source.is_dir():
        root = source if (source / "features.txt").is_file() else source / "UCI HAR Dataset"
        raw = [(root / path).read_bytes() for path in paths]
    else:
        with ZipFile(source) as outer:
            nested = next((n for n in outer.namelist() if n.endswith("UCI HAR Dataset.zip")), None)
            if nested:
                with ZipFile(BytesIO(outer.read(nested))) as inner:
                    raw = _read_members(inner, paths)
            else:
                raw = _read_members(outer, paths)
    features = [line.split(maxsplit=1) for line in raw[0].decode("ascii").splitlines()]
    activities = [line.split() for line in raw[1].decode("ascii").splitlines()]
    if [int(idx) for idx, _ in features] != list(range(1, 562)):
        raise ValueError("Identifiants de caractéristiques UCI HAR invalides.")
    if activities != [[str(idx), label] for idx, label in enumerate(expected_labels, 1)]:
        raise ValueError("Classes UCI HAR invalides.")
    columns = [f"f{int(idx):03d}__{label}" for idx, label in features]
    X = pd.read_csv(BytesIO(raw[2]), sep=r"\s+", header=None, names=columns, dtype="float64")
    y = np.loadtxt(BytesIO(raw[3]), dtype=int, ndmin=1)
    subjects = np.loadtxt(BytesIO(raw[4]), dtype=int, ndmin=1)
    rows, people = {"train": (7352, 21), "test": (2947, 9)}[name]
    if X.shape != (rows, 561) or y.shape != (rows,) or subjects.shape != (rows,):
        raise ValueError(f"Dimensions invalides pour {name}.")
    if set(y) != set(LABELS) or len(set(subjects)) != people or not np.isfinite(X).all().all():
        raise ValueError(f"Données invalides pour {name}.")
    return Split(X, y, subjects)


def _read_members(archive, paths):
    members = set(archive.namelist())
    result = []
    for path in paths:
        member = next((n for n in (path, f"UCI HAR Dataset/{path}") if n in members), None)
        if member is None:
            raise ValueError(f"Fichier UCI HAR introuvable : {path}")
        result.append(archive.read(member))
    return result


def read_input_csv(content, columns):
    """Valide chaque ligne sans réordonner ni imputer les variables."""
    try:
        rows = csv.reader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = next(rows, [])
        if len(header) != len(columns):
            raise ValueError(f"{len(columns)} colonnes attendues, {len(header)} reçues.")
        if header != list(columns):
            mismatch = next(i for i, (want, got) in enumerate(zip(columns, header), 1) if want != got)
            raise ValueError(f"Nom ou ordre incorrect à la colonne {mismatch}. "
                             f"Attendu : {columns[mismatch - 1]}.")
        values = []
        for line, row in enumerate(rows, 2):
            if len(row) != len(columns):
                raise ValueError(f"Ligne {line} : {len(columns)} valeurs attendues, {len(row)} reçues.")
            try:
                values.append([float(value) for value in row])
            except ValueError as exc:
                raise ValueError(f"Ligne {line} : chaque valeur doit être numérique et renseignée.") from exc
        if not values:
            raise ValueError("Le CSV doit contenir au moins une observation.")
        matrix = np.asarray(values, dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("Les valeurs NaN et infinies sont refusées.")
        return pd.DataFrame(matrix, columns=columns)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("CSV UTF-8 attendu, avec virgules et un en-tête valide.") from exc
