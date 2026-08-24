import numpy as np
import pytest

import pandas as pd

from src.stats import bootstrap_mean_ci, paired_ablation_report


def test_bootstrap_mean_ci_is_deterministic_and_contains_mean():
    values = np.array([0.55, 0.60, 0.65, 0.70, 0.75])
    first = bootstrap_mean_ci(values, n_resamples=2000, seed=7)
    second = bootstrap_mean_ci(values, n_resamples=2000, seed=7)

    assert first == second
    assert first[0] < values.mean() < first[1]


def test_bootstrap_mean_ci_rejects_non_subject_vector():
    with pytest.raises(ValueError):
        bootstrap_mean_ci(np.array([0.7]))


def test_paired_ablation_report_preserves_subject_pairing():
    off = pd.DataFrame({"EEGNet": [0.5, 0.6, 0.7]}, index=["S1", "S2", "S3"])
    on = pd.DataFrame({"EEGNet": [0.6, 0.6, 0.8]}, index=["S1", "S2", "S3"])

    row = paired_ablation_report(on, off, ["EEGNet"]).iloc[0]

    assert row["n_subjects"] == 3
    assert row["n_improved"] == 2
    assert row["n_unchanged"] == 1
    assert row["mean_delta"] == pytest.approx(2 / 30)


def test_paired_ablation_report_skips_insufficient_pairs():
    off = pd.DataFrame({"EEGNet": [0.5]}, index=["S1"])
    on = pd.DataFrame({"EEGNet": [0.6]}, index=["S1"])

    report = paired_ablation_report(on, off, ["EEGNet"])

    assert report.empty
    assert "p_holm" in report.columns
