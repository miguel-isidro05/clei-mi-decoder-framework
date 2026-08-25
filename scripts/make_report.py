"""Aggregate all result cells into tables, figures and statistics.

Idempotent: reads whatever cells exist in ``results/raw`` and (re)builds the
report under ``results/report``. Safe to run while a sweep is still in progress.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.aggregate import (  # noqa: E402
    load_cells,
    per_subject_matrix,
    per_subject_results_table,
    summary_table,
)
from src.config import MODELS, RESULTS_DIR, SUBJECTS  # noqa: E402
from src.figures import (  # noqa: E402
    confusion_grid,
    latex_per_subject_table,
    latex_summary_table,
    per_subject_accuracy_bars,
)
REPORT = RESULTS_DIR / "report"


def condition_is_complete(df: pd.DataFrame, protocol: str, sliding: bool) -> bool:
    """Require every public decoder and subject before drawing a confusion grid."""
    subset = df[(df["protocol"] == protocol) & (df["sliding"] == sliding)]
    for model in MODELS:
        subjects = set(subset.loc[subset["model"] == model, "subject"])
        if subjects != set(SUBJECTS):
            return False
    return True


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    all_cells = load_cells()
    unsupported_models = sorted(set(all_cells["model"]) - set(MODELS)) if not all_cells.empty else []
    if unsupported_models:
        print(f"Ignoring cells outside the public five-model roster: {unsupported_models}")
    df = all_cells[all_cells["model"].isin(MODELS)].copy()
    if df.empty:
        print("No result cells yet.")
        return
    df.to_csv(REPORT / "all_results_long.csv", index=False)

    for protocol in sorted(df["protocol"].unique()):
        for sliding in sorted(df[df["protocol"] == protocol]["sliding"].unique()):
            tag = "slideON" if sliding else "slideOFF"
            present = df[(df["protocol"] == protocol) & (df["sliding"] == sliding)]
            n_models = present["model"].nunique()
            print(f"\n=== {protocol} / {tag} ({n_models} models, "
                  f"{present['subject'].nunique()} subjects) ===")
            summ = summary_table(df, protocol, sliding)
            print(summ.to_string())
            summ.to_csv(REPORT / f"summary_{protocol}_{tag}.csv")
            (REPORT / f"table_{protocol}_{tag}.tex").write_text(
                latex_summary_table(df, protocol, sliding)
            )
            per_subject_results_table(df, protocol, sliding).to_csv(
                REPORT / f"per_subject_{protocol}_{tag}.csv"
            )
            (REPORT / f"table_per_subject_{protocol}_{tag}.tex").write_text(
                latex_per_subject_table(df, protocol, sliding)
            )

            mat = per_subject_matrix(df, protocol, "acc", sliding)
            if mat.shape[1] >= 2:
                if protocol == "within_split" and sliding:
                    per_subject_accuracy_bars(
                        mat,
                        REPORT / f"bars_{protocol}_{tag}.png",
                        f"Per-subject accuracy ({protocol}, {tag})",
                    )
                matrix_outputs = {
                    ("within_split", True): "confusion_within_split_slideON.png",
                    ("within_cv", True): "confusion_within_cv_slideON.png",
                    ("loso", False): "confusion_loso_slideOFF.png",
                }
                output_name = matrix_outputs.get((protocol, sliding))
                if output_name and condition_is_complete(df, protocol, sliding):
                    confusion_grid(
                        RESULTS_DIR / "raw",
                        protocol,
                        sliding,
                        REPORT / output_name,
                    )

    print(f"\nReport written to {REPORT}")


if __name__ == "__main__":
    argparse.ArgumentParser(
        description="Aggregate existing result cells into tables, figures and statistics."
    ).parse_args()
    main()
