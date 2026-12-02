import numpy as np
import pandas as pd

from linkedin_analysis.stats import Pairs, bh, bootstrap_ci, bounded_fit, demean, effect, pairwise_by_author


def test_pairwise_accuracy_perfect_reversed_ties_and_within_author_only():
    y = np.array([0.0, 1.0, 2.0, 5.0, 5.5])
    authors = np.array([0, 0, 0, 1, 1])
    assert pairwise_by_author(y, y, authors).mean() == 1.0
    assert pairwise_by_author(y, -y, authors).mean() == 0.0
    assert pairwise_by_author(y, np.zeros(5), authors).mean() == 0.5  # ties count half
    # author 1 scores far lower overall, but the order within each author is right
    assert pairwise_by_author(y, np.array([10, 11, 12, 0, 1.0]), authors).mean() == 1.0


def test_pairs_matches_pairwise_by_author():
    rng = np.random.default_rng(0)
    y, pred = rng.normal(size=60), rng.normal(size=60)
    authors = np.repeat(np.arange(6), 10)
    fast = Pairs(y, authors).per_author(pred)
    slow = pairwise_by_author(y, pred, authors).to_numpy()
    assert np.allclose(fast, slow)


def test_effect_is_within_author():
    # author 1 posts the property and is always higher, but within each author it makes no difference
    y = np.array([0.0, 0.0, 5.0, 5.0])
    x = np.array([0.0, 1.0, 1.0, 1.0])
    authors = np.array([0, 0, 1, 1])
    assert abs(effect(y, x, authors)["beta"]) < 1e-12


def test_bounded_fit_keeps_signs():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2))
    y = X[:, 0] - X[:, 1] + rng.normal(0, 0.1, 200)
    b = bounded_fit(X, y, np.array([1.0, 1.0]), 0.0)  # second weight wants to be negative but is held at >= 0
    assert b[0] > 0.9 and 0.0 <= b[1] < 1e-6


def test_bh_and_bootstrap_and_demean():
    q = bh([0.01, 0.04, 0.03, np.nan])
    assert np.isnan(q[3]) and np.allclose(q[:3], [0.03, 0.04, 0.04])
    ci = bootstrap_ci(pd.Series([0.5, 0.6, 0.7, 0.8]))
    assert ci["mean"] == 0.65 and ci["ci95"][0] <= 0.65 <= ci["ci95"][1]
    assert np.allclose(demean([1.0, 3.0, 10.0], [0, 0, 1]), [-1.0, 1.0, 0.0])
