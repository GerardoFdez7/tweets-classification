"""Carga y validación del conjunto de tweets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("id", "keyword", "location", "text", "target")
CLASS_SLUGS = {0: "no_desastre", 1: "desastre_real"}
CLASS_LABELS = {0: "No es un desastre real", 1: "Desastre real"}
CLASS_COLORS = {0: "#4C78A8", 1: "#E45756"}


def load_dataset(path: Path) -> pd.DataFrame:
    """Lee el CSV de entrada y verifica su esquema antes de analizarlo."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró {path}. Descargue train.csv de la competencia "
            "'Natural Language Processing with Disaster Tweets' y colóquelo en esa ruta."
        )

    data = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"El CSV no tiene las columnas requeridas: {', '.join(missing)}")

    data = data.copy()
    data["text"] = data["text"].fillna("").astype(str)
    data["target"] = pd.to_numeric(data["target"], errors="raise").astype(int)

    unexpected = sorted(set(data["target"].unique()) - {0, 1})
    if unexpected:
        raise ValueError(f"La columna target solo admite 0 y 1, se encontró: {unexpected}")
    return data


def split_by_class(data: pd.DataFrame, column: str = "clean_text") -> dict[int, pd.Series]:
    """Devuelve la columna indicada separada por clase."""
    return {target: data.loc[data["target"] == target, column] for target in (0, 1)}
