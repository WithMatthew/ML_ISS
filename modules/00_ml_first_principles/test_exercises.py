"""Automated verification tests for Module 0 exercises.

Run from repository root:
    pytest modules/00_ml_first_principles/test_exercises.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mllab.data import make_volatility_dataset


def _load_exercises():
    path = Path(__file__).resolve().parent / "exercises.py"
    spec = importlib.util.spec_from_file_location("m0_exercises", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load_exercises()


def test_ex1_mse_loss_basic():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    assert ex.mse_loss(y_true, y_pred) == pytest.approx(0.0)

    y_pred2 = np.array([2.0, 4.0, 3.0])  # errors: 1, 2, 0 -> sq: 1, 4, 0 -> mean = 5/3
    val = ex.mse_loss(y_true, y_pred2)
    assert isinstance(val, float)
    assert val == pytest.approx(5.0 / 3.0)


def test_ex2_fit_line_gd_recovers_true_slope_and_intercept():
    rng = np.random.default_rng(42)
    x = rng.uniform(-2.0, 2.0, size=200)
    true_w, true_b = 2.5, -1.2
    y = true_w * x + true_b + rng.normal(0.0, 0.1, size=200)

    w, b, history = ex.fit_line_gd(x, y, lr=0.05, n_steps=400)

    assert len(history) == 400
    assert history[-1] < history[0] * 0.05, "Loss should drop sharply during gradient descent!"
    assert w == pytest.approx(true_w, abs=0.05)
    assert b == pytest.approx(true_b, abs=0.05)


def test_ex3_time_split_order_and_validation():
    X = np.arange(100)
    y = np.arange(100) * 10

    X_tr, X_te, y_tr, y_te = ex.time_split(X, y, train_ratio=0.75)
    assert len(X_tr) == 75 and len(X_te) == 25
    assert X_tr[-1] < X_te[0], "All training samples must come strictly before test samples!"
    np.testing.assert_array_equal(y_tr, X_tr * 10)
    np.testing.assert_array_equal(y_te, X_te * 10)

    with pytest.raises(ValueError):
        ex.time_split(X, y[:90], train_ratio=0.8)
    with pytest.raises(ValueError):
        ex.time_split(X, y, train_ratio=1.2)


def test_end_to_end_predicting_future_volatility_beats_constant_baseline():
    """Put all 3 functions together on volatility data: your model should beat guessing the mean!"""
    df = make_volatility_dataset(ticker="SPY", past_window=20, future_window=5, source="synthetic", verbose=False)
    X = df["past_vol"].values
    y = df["future_vol"].values

    X_tr, X_te, y_tr, y_te = ex.time_split(X, y, train_ratio=0.8)
    w, b, _ = ex.fit_line_gd(X_tr, y_tr, lr=0.2, n_steps=800)

    test_pred = w * X_te + b
    model_mse = ex.mse_loss(y_te, test_pred)

    # Naive baseline: always guess the training average volatility
    baseline_pred = np.full_like(y_te, y_tr.mean())
    baseline_mse = ex.mse_loss(y_te, baseline_pred)

    assert w > 0.2, "Learned slope should be positive (higher past vol -> higher future vol)."
    assert model_mse < baseline_mse * 0.85, (
        f"Expected linear model MSE ({model_mse:.6f}) to clearly beat mean baseline ({baseline_mse:.6f})."
    )
