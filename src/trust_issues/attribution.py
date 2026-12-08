"""Estimate W (p x K): the average marginal effect of each source on each candidate, in nats.

Size control. Adding |v| (number of kept sources) as a regressor, as
originally planned, does not work: |v| = sum_s v_s is an exact linear
combination of the mask columns, so its coefficient cannot be separated from
the per-source coefficients. Lasso would split the effect between them
according to the penalty, not the data. A *linear* "more text" effect is
indistinguishable from every source having a small equal effect, and any
linear model must treat it that way.

What can be separated is curvature: models behaving differently on very
short or very long prompts. We add the centered quadratic (|v| - p/2)^2.
Under i.i.d. Bernoulli(1/2) masks it is uncorrelated with every v_s in
expectation, so it absorbs curvature without biasing phi. A shared linear
shift adds the same constant c_k to a whole column of W, which cancels in
the spread d_s only when c_k is equal across candidates. Check this with
noise documents, which should come out near zero.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Lasso, LinearRegression


def design_matrix(V: np.ndarray, size_control: bool = True) -> np.ndarray:
    X = V.astype(float)
    if size_control:
        p = V.shape[1]
        X = np.column_stack([X, (V.sum(1) - p / 2.0) ** 2])
    return X


def fit_W(V: np.ndarray, Y: np.ndarray, alpha: float = 0.05, size_control: bool = True) -> np.ndarray:
    """Regress each column of Y on the mask columns of V. Returns (p, K).

    alpha is fixed, not cross-validated (a question has only 64 masks); alpha=0 gives OLS.
    sklearn's Lasso minimizes (1/2n)||y - Xw||^2 + alpha*||w||_1, so for a
    Bernoulli(1/2) column (variance 1/4) the soft threshold is about
    4*alpha nats: alpha=0.05 zeroes effects under ~0.2 nats.
    Binary columns are not standardized, so coefficients stay in nats.
    """
    p = V.shape[1]
    X = design_matrix(V, size_control)
    reg = LinearRegression() if alpha == 0 else Lasso(alpha=alpha, max_iter=50_000)
    reg.fit(X, Y)
    coef = np.atleast_2d(reg.coef_)          # (K, n_features)
    return coef[:, :p].T.copy()


def diff_of_means(V: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Assumption-free check: mean(Y | v_s=1) - mean(Y | v_s=0), per source. Returns (p, K).

    NaN for a source that is always kept or always dropped in this design.
    """
    p, K = V.shape[1], Y.shape[1]
    out = np.full((p, K), np.nan)
    for s in range(p):
        on, off = V[:, s] == 1, V[:, s] == 0
        if on.any() and off.any():
            out[s] = Y[on].mean(0) - Y[off].mean(0)
    return out
