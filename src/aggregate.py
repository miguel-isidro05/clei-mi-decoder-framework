"""Aggregate per-cell JSON results into tidy tables for the paper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RESULTS_DIR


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
            }
        )
    return pd.DataFrame(rows)


def summary_table(df: pd.DataFrame, protocol: str, sliding: bool = True) -> pd.DataFrame:
    """Mean +/- SD per model for a given protocol (accuracy, kappa, F1)."""
    sub = df[(df["protocol"] == protocol) & (df["sliding"] == sliding)]
    agg = (
        sub.groupby("model")[["acc", "kappa", "f1"]]
        .agg(["mean", "std"])
        .round(3)
    )
    return agg


def per_subject_matrix(
    df: pd.DataFrame, protocol: str, metric: str = "acc", sliding: bool = True
) -> pd.DataFrame:
    """Subjects x models matrix of one metric (for stats and per-subject tables)."""
    sub = df[(df["protocol"] == protocol) & (df["sliding"] == sliding)]
    return sub.pivot_table(index="subject", columns="model", values=metric)
