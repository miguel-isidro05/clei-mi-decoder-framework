from __future__ import annotations

import pandas as pd
import pytest

from src.aggregate import per_subject_results_table, summary_table
from src.config import MODELS
from src.figures import latex_per_subject_table, latex_summary_table


def _results_frame() -> pd.DataFrame:
    rows = []
    for subject, delta in (("S02", 0.0), ("S03", 0.1)):
        for index, model in enumerate(MODELS):
            rows.append(
                {
                    "protocol": "within_split",
                    "sliding": True,
                    "model": model,
                    "subject": subject,
                    "acc": 0.60 + index * 0.01 + delta,
                    "kappa": 0.20 + index * 0.01 + delta,
                    "f1": 0.59 + index * 0.01 + delta,
                }
            )
    return pd.DataFrame(rows)


def test_summary_table_uses_the_public_five_model_order() -> None:
    table = summary_table(_results_frame(), "within_split", True)

    assert list(table.index) == MODELS
    assert table.loc["CSP+LDA", ("acc", "std")] == 0.071


def test_per_subject_table_contains_accuracy_and_kappa_for_every_model() -> None:
    table = per_subject_results_table(_results_frame(), "within_split", True)

    assert list(table.index) == ["S02", "S03"]
    assert list(table.columns) == [
        column
        for model in MODELS
        for column in (
            f"{model}_acc",
            f"{model}_acc_sd",
            f"{model}_kappa",
            f"{model}_kappa_sd",
        )
    ]


def test_latex_tables_include_only_the_public_roster() -> None:
    df = _results_frame()
    summary = latex_summary_table(df, "within_split", True)
    per_subject = latex_per_subject_table(df, "within_split", True)

    for model in MODELS:
        assert model in summary
        assert model in per_subject
    assert "DeepConvNet" not in summary
    assert "DeepConvNet" not in per_subject


def test_per_subject_cv_table_uses_the_fold_mean_and_standard_deviation() -> None:
    df = _results_frame()
    df["protocol"] = "within_cv"
    df["fold_metrics"] = [
        [{"acc": 0.60, "kappa": 0.20}, {"acc": 0.80, "kappa": 0.40}]
        for _ in range(len(df))
    ]

    table = per_subject_results_table(df, "within_cv", True)

    assert table.loc["S02", "CSP+LDA_acc"] == pytest.approx(0.7)
    assert table.loc["S02", "CSP+LDA_acc_sd"] == pytest.approx(0.141, abs=1e-3)
    assert table.loc["S02", "CSP+LDA_kappa"] == pytest.approx(0.3)
    assert table.loc["S02", "CSP+LDA_kappa_sd"] == pytest.approx(0.141, abs=1e-3)
