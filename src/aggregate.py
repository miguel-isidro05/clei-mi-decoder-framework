"""Aggregate per-cell JSON results into tidy tables for the paper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import MODELS, RESULTS_DIR


def load_cells(raw_dir: Path | None = None) -> pd.DataFrame:
    """Load every result cell into a long DataFrame (one row per model/subject)."""
    raw_dir = raw_dir or (RESULTS_DIR / "raw")
    rows = []
    for path in sorted(Path(raw_dir).glob("*.json")):
        d = json.loads(path.read_text())
        tag = "slideON" if "slideON" in path.name else "slideOFF"
        rows.append(
            {
                "protocol": d["protocol"],
                "sliding": tag == "slideON",
                "model": d["model"],
                "subject": d["subject"],
                **d["metrics"],
                "fold_metrics": d.get("fold_metrics"),
            }
        )
    return pd.DataFrame(rows)


def summary_table(df: pd.DataFrame, protocol: str, sliding: bool = True) -> pd.DataFrame:
    """Mean +/- SD per model for a given protocol (accuracy, kappa, F1)."""
    sub = df[(df["protocol"] == protocol) & (df["sliding"] == sliding)]
    present_models = [model for model in MODELS if model in set(sub["model"])]
    agg = (
        sub.groupby("model")[["acc", "kappa", "f1"]]
        .agg(["mean", "std"])
        .round(3)
    )
    return agg.reindex(present_models)


def per_subject_matrix(
    df: pd.DataFrame, protocol: str, metric: str = "acc", sliding: bool = True
) -> pd.DataFrame:
    """Subjects x models matrix of one metric (for stats and per-subject tables)."""
    sub = df[(df["protocol"] == protocol) & (df["sliding"] == sliding)]
    matrix = sub.pivot_table(index="subject", columns="model", values=metric)
    return matrix.reindex(columns=[model for model in MODELS if model in matrix])


def per_subject_results_table(
    df: pd.DataFrame, protocol: str, sliding: bool = True
) -> pd.DataFrame:
    """Wide per-subject test table with accuracy and kappa for every decoder."""
    sub = df[(df["protocol"] == protocol) & (df["sliding"] == sliding)]
    rows: dict[str, pd.Series] = {}

    def fold_summary(
        values: object, metric: str, fallback: float
    ) -> tuple[float, float]:
        if not isinstance(values, list) or len(values) < 2:
            return fallback, float("nan")
        fold_values = np.asarray([fold[metric] for fold in values], dtype=float)
        return float(fold_values.mean()), float(fold_values.std(ddof=1))

    for model in MODELS:
        model_rows = sub[sub["model"] == model].set_index("subject")
        if model_rows.empty:
            continue
        fold_values = (
            model_rows["fold_metrics"]
            if "fold_metrics" in model_rows
            else pd.Series(float("nan"), index=model_rows.index)
        )
        accuracy_summary = pd.DataFrame(
            [
                fold_summary(values, "acc", float(model_rows.loc[subject, "acc"]))
                for subject, values in fold_values.items()
            ],
            index=model_rows.index,
            columns=[f"{model}_acc", f"{model}_acc_sd"],
        )
        kappa_summary = pd.DataFrame(
            [
                fold_summary(values, "kappa", float(model_rows.loc[subject, "kappa"]))
                for subject, values in fold_values.items()
            ],
            index=model_rows.index,
            columns=[f"{model}_kappa", f"{model}_kappa_sd"],
        )
        rows[f"{model}_acc"] = accuracy_summary[f"{model}_acc"]
        rows[f"{model}_acc_sd"] = accuracy_summary[f"{model}_acc_sd"]
        rows[f"{model}_kappa"] = kappa_summary[f"{model}_kappa"]
        rows[f"{model}_kappa_sd"] = kappa_summary[f"{model}_kappa_sd"]
    return pd.DataFrame(rows).sort_index().round(3)
