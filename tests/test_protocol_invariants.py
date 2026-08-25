"""Fast invariants for the benchmark protocols; no model training required."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import warnings

import src.evaluation as evaluation
from src.augmentation import AUGMENTATION_REGISTRY, prepare_deep_training_inputs
from src.data import SubjectData
from src.config import DEEP_MODELS, MODELS
from src.models import DEEP_HPARAMS, MODEL_REGISTRY, _build_module, model_owns_filterbank
from src.preprocessing import (
    build_overlapping_windows,
    center_crop,
    split_fit_validation_test,
    stratified_split,
    zscore_fit_train_apply,
)


def test_stratified_split_is_disjoint_and_balanced() -> None:
    y = np.array([0] * 80 + [1] * 80)
    train, test = stratified_split(y, train_ratio=0.7, seed=0)
    assert set(train).isdisjoint(test)
    assert len(train) + len(test) == len(y)
    assert y[train].mean() == 0.5
    assert y[test].mean() == 0.5


def test_curve_split_is_approximately_56_14_30_and_disjoint() -> None:
    y = np.array([0] * 80 + [1] * 80)
    fit, validation, test = split_fit_validation_test(y, seed=0)
    assert set(fit).isdisjoint(validation)
    assert set(fit).isdisjoint(test)
    assert set(validation).isdisjoint(test)
    assert len(fit) + len(validation) + len(test) == len(y)
    assert (len(fit), len(validation), len(test)) == (89, 23, 48)
    # Exact 50/50 is impossible in the odd-sized fitting partitions; every
    # stratified partition remains within one trial of balance.
    for partition in (fit, validation, test):
        counts = np.bincount(y[partition], minlength=2)
        assert abs(int(counts[0]) - int(counts[1])) <= 1


def test_zscore_uses_training_statistics_only() -> None:
    train = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    test = np.full((1, 3, 4), 10_000.0, dtype=np.float32)
    train_z, test_z, mean, std = zscore_fit_train_apply(train, test)
    np.testing.assert_allclose(train_z.mean(axis=(0, 2)), 0.0, atol=1e-6)
    np.testing.assert_allclose(mean, train.mean(axis=(0, 2), keepdims=True))
    assert np.all(test_z > 100)
    assert np.all(std > 0)


def test_sliding_windows_never_mix_trials() -> None:
    x = np.stack(
        [np.full((2, 501), fill_value=i, dtype=np.float32) for i in range(3)]
    )
    y = np.array([0, 1, 0])
    windows, labels = build_overlapping_windows(
        x, y, window_samples=251, step_samples=50
    )
    assert windows.shape == (18, 2, 251)
    np.testing.assert_array_equal(labels, np.repeat(y, 6))
    for trial_index in range(3):
            assert np.all(windows[trial_index * 6 : (trial_index + 1) * 6] == trial_index)


def test_augmentation_registry_matches_no_augmentation_control() -> None:
    x = np.zeros((3, 2, 501), dtype=np.float32)
    y = np.array([0, 1, 0])
    augmented_x, augmented_y = prepare_deep_training_inputs(x, y, enabled=True)
    control_x, control_y = prepare_deep_training_inputs(x, y, enabled=False)
    assert set(AUGMENTATION_REGISTRY) == {"sliding_window"}
    assert augmented_x.shape == (18, 2, 251)
    np.testing.assert_array_equal(augmented_y, np.repeat(y, 6))
    assert control_x.shape == (3, 2, 251)
    np.testing.assert_array_equal(control_y, y)


def test_center_crop_shape_and_alignment() -> None:
    x = np.arange(501, dtype=np.float32)[None, None, :]
    cropped = center_crop(x, 251)
    assert cropped.shape == (1, 1, 251)
    assert cropped[0, 0, 0] == 125
    assert cropped[0, 0, -1] == 375


def test_loso_never_includes_held_out_subject(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each LOSO fold must contain all and only the other subjects."""
    data = {
        subject: SubjectData(
            subject,
            np.full((2, 15, 20), index, dtype=np.float32),
            np.array([0, 1]),
            125.0,
        )
        for index, subject in enumerate(("S1", "S2", "S3"))
    }
    observed: list[tuple[set[float], float]] = []

    def fake_fit_predict(
        model_name, x_train, y_train, x_test, y_test, **kwargs
    ):
        observed.append((set(np.unique(x_train).tolist()), float(x_test[0, 0, 0])))
        return y_test, y_test

    monkeypatch.setattr(evaluation, "fit_predict", fake_fit_predict)
    evaluation.run_loso("CSP+LDA", data, use_sliding=False, device="cpu")

    assert observed == [({1.0, 2.0}, 0.0), ({0.0, 2.0}, 1.0), ({0.0, 1.0}, 2.0)]

    observed.clear()
    evaluation.run_loso(
        "CSP+LDA",
        data,
        use_sliding=False,
        device="cpu",
        target_subjects=["S2"],
    )
    assert observed == [({0.0, 2.0}, 1.0)]


def test_sliding_flag_does_not_augment_csp(monkeypatch: pytest.MonkeyPatch) -> None:
    """The global sliding condition must not alter the classical baseline."""
    calls = {"windows": 0, "train_shape": None, "test_shape": None}

    monkeypatch.setattr(
        evaluation,
        "preprocess_partition",
        lambda train, test, **kwargs: (train, test),
    )

    def forbidden_augmentation(*args, **kwargs):
        calls["windows"] += 1
        raise AssertionError("CSP+LDA must not receive sliding windows")

    class FakeCSP:
        def fit(self, x, y):
            calls["train_shape"] = x.shape
            return self

        def predict(self, x):
            calls["test_shape"] = x.shape
            return np.zeros(len(x), dtype=np.int64)

    monkeypatch.setattr(evaluation, "prepare_deep_training_inputs", forbidden_augmentation)
    monkeypatch.setattr(evaluation, "make_csp_lda", FakeCSP)
    x_train = np.zeros((4, 15, 501), dtype=np.float32)
    x_test = np.zeros((2, 15, 501), dtype=np.float32)
    y_train = np.array([0, 1, 0, 1])
    y_test = np.array([0, 1])

    evaluation.fit_predict(
        "CSP+LDA",
        x_train,
        y_train,
        x_test,
        y_test,
        use_sliding=True,
        device="cpu",
    )

    assert calls == {
        "windows": 0,
        "train_shape": (4, 15, 501),
        "test_shape": (2, 15, 501),
    }


def test_deep_no_sliding_uses_one_center_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """The augmentation control changes window count, not input duration."""
    calls = {"train_shape": None, "test_shape": None, "n_times": None}

    monkeypatch.setattr(
        evaluation,
        "preprocess_partition",
        lambda train, test, **kwargs: (train, test),
    )
    monkeypatch.setattr(evaluation, "set_seeds", lambda seed: None)

    class FakeDeep:
        def fit(self, x, y):
            calls["train_shape"] = x.shape
            return self

        def predict(self, x):
            calls["test_shape"] = x.shape
            return np.zeros(len(x), dtype=np.int64)

    def fake_factory(name, *, n_chans, n_times, device, seed):
        calls["n_times"] = n_times
        return FakeDeep()

    monkeypatch.setattr(evaluation, "make_deep_classifier", fake_factory)
    x_train = np.zeros((4, 15, 501), dtype=np.float32)
    x_test = np.zeros((2, 15, 501), dtype=np.float32)

    evaluation.fit_predict(
        "EEGNet",
        x_train,
        np.array([0, 1, 0, 1]),
        x_test,
        np.array([0, 1]),
        use_sliding=False,
        device="cpu",
    )

    assert calls == {
        "train_shape": (4, 15, 251),
        "test_shape": (2, 15, 251),
        "n_times": 251,
    }


def test_deepconvnet_short_window_is_explicit_and_warning_free() -> None:
    """The 251-sample Deep4Net must not rely on runtime auto-scaling."""
    with warnings.catch_warnings(record=True) as caught:
        model = _build_module("DeepConvNet", n_chans=15, n_times=251)
    assert not caught
    assert model.filter_time_length == 10
    assert model.pool_time_length == 1
    assert model.pool_time_stride == 1
    assert model.filter_length_2 == 5
    assert model.filter_length_3 == 5
    assert model.filter_length_4 == 5
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 233_652


def test_model_registry_marks_only_fbcnet_as_owner_of_filterbank() -> None:
    assert model_owns_filterbank("FBCNet")
    assert not model_owns_filterbank("EEGNet")
    assert not model_owns_filterbank("CSP+LDA")


def test_six_model_roster_keeps_fbcnet_and_excludes_eeginceptionmi() -> None:
    expected_models = [
        "CSP+LDA", "EEGNet", "ShallowConvNet", "DeepConvNet",
        "EEGConformer", "FBCNet",
    ]
    expected_deep_models = expected_models[1:]
    assert MODELS == expected_models
    assert DEEP_MODELS == expected_deep_models
    assert set(DEEP_HPARAMS) == set(expected_deep_models)
    assert set(MODEL_REGISTRY) == set(expected_models)


def test_fbcnet_accepts_low_cost_input() -> None:
    model = _build_module("FBCNet", n_chans=15, n_times=251)
    output = model(torch.zeros((2, 15, 251), dtype=torch.float32))
    assert tuple(output.shape) == (2, 2)
