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

from src.aggregate import load_cells, per_subject_matrix, summary_table  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402
from src.figures import (  # noqa: E402
    confusion_grid,
    latex_summary_table,
    paired_augmentation_plot,
    per_subject_accuracy_bars,
    roc_protocol_grid,
)
from src.stats import bootstrap_mean_ci, full_report, paired_ablation_report  # noqa: E402

REPORT = RESULTS_DIR / "report"


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    df = load_cells()
    if df.empty:
        print("No result cells yet.")
        return
    df.to_csv(REPORT / "all_results_long.csv", index=False)
    ci_rows = []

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
            for model, scores in present.groupby("model"):
                subject_scores = scores["acc"].to_numpy()
                # A one-subject smoke run is valid for checking the execution
                # path but cannot support a subject-level bootstrap interval.
                # Preserve the report rather than making smoke validation fail.
                if len(subject_scores) >= 2:
                    low, high = bootstrap_mean_ci(subject_scores)
                else:
                    low, high = float("nan"), float("nan")
                ci_rows.append({
                    "protocol": protocol,
                    "sliding": bool(sliding),
                    "model": model,
                    "mean_accuracy": subject_scores.mean(),
                    "ci95_low": low,
                    "ci95_high": high,
                    "n_subjects": scores["subject"].nunique(),
                })
            (REPORT / f"table_{protocol}_{tag}.tex").write_text(
                latex_summary_table(df, protocol, sliding)
            )

            mat = per_subject_matrix(df, protocol, "acc", sliding)
            if mat.shape[1] >= 2:
                per_subject_accuracy_bars(
                    mat, REPORT / f"bars_{protocol}_{tag}.png",
                    f"Per-subject accuracy ({protocol}, {tag})",
                )
                # The manuscript uses one interpretable held-out-test matrix:
                # primary within-session CV with augmentation enabled. The
                # remaining conditions remain available as raw predictions.
                if protocol == "within_cv" and sliding:
                    confusion_grid(
                        RESULTS_DIR / "raw",
                        protocol,
                        sliding,
                        REPORT / "confusion_within_cv_slideON.png",
                    )
                # Statistics need >=2 models and >=3 subjects with full coverage.
                clean = mat.dropna(axis=0)
                if clean.shape[0] >= 3 and clean.shape[1] >= 3:
                    rep = full_report(clean)
                    print("Friedman:", rep["friedman"])
                    print("Avg ranks:\n", rep["avg_ranks"].to_string())
                    rep["pairwise_wilcoxon_holm"].to_csv(
                        REPORT / f"stats_pairwise_{protocol}_{tag}.csv", index=False
                    )
                    with open(REPORT / f"stats_{protocol}_{tag}.txt", "w") as fh:
                        fh.write(f"Friedman: {rep['friedman']}\n\n")
                        fh.write("Average ranks (1=best):\n")
                        fh.write(rep["avg_ranks"].to_string() + "\n\n")
                        fh.write("Pairwise Wilcoxon (Holm):\n")
                        fh.write(rep["pairwise_wilcoxon_holm"].to_string(index=False))

    pd.DataFrame(ci_rows).to_csv(REPORT / "bootstrap_accuracy_ci.csv", index=False)
    roc_protocol_grid(
        RESULTS_DIR / "raw", REPORT / "roc_all_protocols.png"
    )
    split_on = per_subject_matrix(df, "within_split", "acc", True)
    split_off = per_subject_matrix(df, "within_split", "acc", False)
    if not split_on.empty and not split_off.empty:
        paired_augmentation_plot(
            split_on, split_off, REPORT / "augmentation_paired_subjects.png"
        )
        deep_models = [
            m for m in split_on.columns
            if m != "CSP+LDA" and m in split_off.columns
        ]
        paired_ablation_report(split_on, split_off, deep_models).to_csv(
            REPORT / "stats_augmentation_ablation.csv", index=False
        )

    print(f"\nReport written to {REPORT}")


if __name__ == "__main__":
    argparse.ArgumentParser(
        description="Aggregate existing result cells into tables, figures and statistics."
    ).parse_args()
    main()
