"""Module 0 Exercises: MSE Loss, Gradient Descent from Scratch & Time Split.

Every function here takes ~5-12 lines of clean NumPy code.
Run verification from repository root:
    pytest modules/00_ml_first_principles/test_exercises.py
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Exercise 1: Mean Squared Error (MSE) Loss
# ---------------------------------------------------------------------------
def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Squared Error between true targets and predictions.

    Formula:
        MSE = mean((y_pred - y_true) ** 2)

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth values of shape (n,).
    y_pred : np.ndarray
        Model predictions of shape (n,).

    Returns
    -------
    float
        Scalar MSE value.
    """
    # TODO: Convert inputs to numpy arrays and return float(np.mean((y_pred - y_true) ** 2))
    raise NotImplementedError("Complete Exercise 1: mse_loss")


# ---------------------------------------------------------------------------
# Exercise 2: 1D Linear Regression via Gradient Descent (Pure NumPy)
# ---------------------------------------------------------------------------
def fit_line_gd(
    x: np.ndarray,
    y: np.ndarray,
    lr: float = 0.05,
    n_steps: int = 400,
) -> tuple[float, float, list[float]]:
    """Fit a straight line `y_pred = w * x + b` by minimizing MSE via Gradient Descent.

    Loss function:
        L(w, b) = (1 / n) * sum_i (w * x_i + b - y_i)^2

    Gradients (partial derivatives of L with respect to w and b):
        error  = (w * x + b) - y
        grad_w = (2 / n) * sum(error * x)   # == 2 * np.mean(error * x)
        grad_b = (2 / n) * sum(error)       # == 2 * np.mean(error)

    Update rule at each step:
        w = w - lr * grad_w
        b = b - lr * grad_b

    Requirements
    ------------
    1. Initialize `w = 0.0`, `b = 0.0`, and `loss_history = []`.
    2. Repeat `n_steps` times:
       - compute `y_pred = w * x + b`
       - append `mse_loss(y, y_pred)` to `loss_history`
       - compute `grad_w` and `grad_b`, then update `w` and `b`
    3. Return `(float(w), float(b), loss_history)`.
    """
    # TODO: Implement 1D gradient descent loop
    raise NotImplementedError("Complete Exercise 2: fit_line_gd")


# ---------------------------------------------------------------------------
# Exercise 3: Chronological Train / Test Split
# ---------------------------------------------------------------------------
def time_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split time-ordered arrays (X, y) chronologically without shuffling.

    Parameters
    ----------
    X : np.ndarray
        Input features ordered from oldest to newest (length N).
    y : np.ndarray
        Target values ordered from oldest to newest (length N).
    train_ratio : float
        Fraction of earliest samples used for training (must satisfy 0 < train_ratio < 1).

    Returns
    -------
    (X_train, X_test, y_train, y_test)
        Split index is `split_idx = int(len(X) * train_ratio)`.
        - Train gets `[:split_idx]`
        - Test  gets `[split_idx:]`

    Requirements
    ------------
    1. Raise ValueError if `len(X) != len(y)` or `not (0.0 < train_ratio < 1.0)`.
    2. Never shuffle! Preserve exact chronological order.
    """
    # TODO: Validate inputs and slice X, y at split_idx
    raise NotImplementedError("Complete Exercise 3: time_split")
