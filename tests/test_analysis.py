"""Analysis checks on synthetic data (no GPU)."""

import numpy as np
import pytest

from trust_issues.attribution import diff_of_means, fit_W
from trust_issues.conflict import conflict, max_second_answer_prob, pairwise_opposition
from trust_issues.masks import sample_masks


def simulate(W_true, n=32, noise=0.05, seed=0, curvature=0.0):
    rng = np.random.default_rng(seed)
    p = W_true.shape[0]
    V = sample_masks(n, p, rng)
    size = (V.sum(1) - p / 2) ** 2
    Y = V @ W_true + curvature * size[:, None] + noise * rng.standard_normal((n, W_true.shape[1])) - 5.0
    return V, Y


# Sources 0,1 support answer 0; source 2 supports answer 1; source 3 is noise.
W_TRUE = np.array([[2.0, -1.5], [1.8, -1.2], [-1.0, 2.5], [0.0, 0.0]])


@pytest.mark.parametrize("alpha", [0.0, 0.01])
def test_fit_W_recovers_planted_effects(alpha):
    V, Y = simulate(W_TRUE, n=64)
    assert np.allclose(fit_W(V, Y, alpha=alpha), W_TRUE, atol=0.15)
    assert np.allclose(diff_of_means(V, Y), W_TRUE, atol=0.6)


def test_size_curvature_is_absorbed():
    V, Y = simulate(W_TRUE, n=64, curvature=0.3)
    assert np.allclose(fit_W(V, Y, alpha=0.0, size_control=True), W_TRUE, atol=0.2)


def test_noise_source_gets_near_zero_spread():
    V, Y = simulate(W_TRUE)
    res = conflict(fit_W(V, Y), threshold=0.3)
    assert res.spread[3] < 0.3 and res.allegiance[3] == -1
    assert list(res.allegiance[:3]) == [0, 0, 1]
    assert list(res.counts) == [2, 1]


def test_rho_zero_when_one_sided_and_one_when_balanced():
    one_sided = np.array([[1.0, -1.0], [1.0, -1.0]])
    balanced = np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert conflict(one_sided).rho == 0.0
    assert conflict(balanced).rho == pytest.approx(1.0)


def test_abstain_column_is_ignored():
    W = np.array([[1.0, -1.0, 5.0], [-1.0, 1.0, 5.0]])   # column 2 = abstain
    res = conflict(W, abstain_idx=2)
    assert list(res.allegiance) == [0, 1] and res.rho == pytest.approx(1.0)
    assert res.mass[2] == 0


def test_single_real_candidate_has_no_conflict():
    res = conflict(np.array([[1.0, 3.0], [2.0, 0.0]]), abstain_idx=1)
    assert res.rho == 0.0 and (res.spread == 0).all()


def test_spread_variants_ignore_unsupported_candidate():
    # Column 2 is a junk candidate both sources push down hard.
    W = np.array([[3.0, -1.0, -10.0], [-1.0, 1.0, -10.0]])
    assert conflict(W, spread="range").spread[1] == pytest.approx(11.0)
    assert conflict(W, spread="margin").spread[1] == pytest.approx(2.0)
    assert conflict(W, spread="pospull").spread[1] == pytest.approx(1.0)
    assert conflict(W, spread="margin").rho == pytest.approx(2.0 / 4.0)


def test_m2_keeps_size_where_rho_does_not():
    # A: clean question, weak sources, one small stray push. B: strong majority vs a real dissenter.
    A = np.array([[1.2, 0.0], [0.8, 0.0], [0.0, 1.0]])
    B = np.array([[9.0, 0.0], [8.0, 0.0], [7.0, 0.0], [6.0, 0.0], [0.0, 10.0]])
    ra, rb = conflict(A, spread="margin"), conflict(B, spread="margin")
    assert ra.rho == pytest.approx(0.5) and rb.rho == pytest.approx(10 / 30)
    assert ra.rho > rb.rho                      # the ratio ranks the clean question higher
    assert (ra.m2, rb.m2) == (pytest.approx(1.0), pytest.approx(10.0))   # the size does not


def test_pairwise_opposition_ignores_two_phrasings_of_one_answer():
    # Columns: "1,045", "1,045 people" (same answer), "533". Sources 0-1 push both phrasings
    # up, source 2 pushes "533".
    same = np.array([[3.0, 3.2, -2.0], [2.8, 2.6, -1.5], [-2.0, -2.1, 4.0]])
    phrasings_only = same[:2]
    assert pairwise_opposition(phrasings_only) == pytest.approx(0.0, abs=0.5)
    assert conflict(phrasings_only, spread="margin").m2 > 0      # margin splits them into two sides
    assert pairwise_opposition(same) > 4.0


def test_max_second_answer_prob():
    Y_full = np.array([-0.1, -3.0, -5.0])                 # last column = unknown
    Y_ctx = np.array([[-4.0, -0.2, -3.0], [-1.0, -2.0, -0.5]])
    assert max_second_answer_prob(Y_full, Y_ctx, abstain_idx=2) == pytest.approx(0.923, abs=1e-3)
    assert max_second_answer_prob(Y_full[[0, 2]], Y_ctx[:, [0, 2]], abstain_idx=1) == 0.0  # one real candidate
