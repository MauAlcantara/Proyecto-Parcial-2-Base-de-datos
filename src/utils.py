"""
Utilidades comunes para el Proyecto Parcial 2:
- Limpieza de valores centinela corruptos (-999.0, -50.0, 999999.9)
- Normalización de cadenas categóricas con espacios y mayúsculas/minúsculas inconsistentes
- Configuración estética y guardado de figuras enumeradas en alta resolución
- Serialización segura de métricas a JSON
"""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SENTINEL_VALUES = (-999.0, -50.0, 999999.9)

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "resultados"
FIGURES_DIR = RESULTS_DIR / "figuras"


def ensure_dirs() -> None:
    """Crea las carpetas de salida si no existen."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def configure_plots() -> None:
    """Configura un estilo limpio y académico para todas las figuras enumeradas."""
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
    })


def clean_sentinels(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, int]:
    """
    Reemplaza valores centinela corruptos (-999.0, -50.0, 999999.9) por NaN in-place.
    Retorna un diccionario con el conteo de valores corruptos detectados por columna.
    """
    corrupt_counts = {}
    for col in numeric_cols:
        if col not in df.columns:
            continue
        mask = df[col].isin(SENTINEL_VALUES)
        cnt = int(mask.sum())
        if cnt > 0:
            df.loc[mask, col] = np.nan
        corrupt_counts[col] = cnt
    return corrupt_counts


def clean_categorical(
    series: pd.Series,
    canonical_map: dict[str, str] | None = None,
    unknown_label: str = "Desconocido",
) -> tuple[pd.Series, int]:
    """
    Limpia espacios en blanco al inicio/final y homogeniza capitalización.
    Retorna la serie limpia y la cantidad de registros que presentaban formato sucio.
    """
    raw_notna = series.notna()
    stripped = series.astype("object").where(raw_notna, np.nan)
    lowered = stripped.str.strip().str.lower()
    if canonical_map is not None:
        cleaned = lowered.map(canonical_map)
    else:
        cleaned = stripped.str.strip()
    dirty_mask = raw_notna & (series != cleaned)
    dirty_count = int(dirty_mask.sum())
    cleaned = cleaned.fillna(unknown_label)
    return cleaned, dirty_count


def save_figure(fig: plt.Figure, filename: str) -> str:
    """Guarda una figura con márgenes ajustados y cierra la instancia."""
    ensure_dirs()
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return str(out_path)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Tipo no serializable a JSON: {type(obj)}")


def save_json(data: dict, filename: str) -> str:
    """Guarda un diccionario de métricas en la carpeta resultados/."""
    ensure_dirs()
    out_path = RESULTS_DIR / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_default)
    return str(out_path)
