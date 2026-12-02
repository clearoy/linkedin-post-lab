"""Statistics used by the six-label pipeline. Every comparison is between posts by the same author.

  demean, within_ols, effect, bh     one question's within-author effect, author-clustered errors, BH correction
  bounded_fit, oof_predictions       a scorecard's weights: sign-fixed ridge, and out-of-fold scores over author folds
  Pairs, pairwise_by_author          pairwise accuracy: for two posts by the same author whose label differs by
                                     at least 0.1, how often the higher-scoring one is higher (50% = coin flip)
  bootstrap_ci                       95% range over authors (author bootstrap), optionally of a paired difference
"""

import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.optimize import lsq_linear

YES = 0.5  # P(yes) at or above this counts as "the post has it"
MIN_GAP = 0.1  # pairs whose label differs by less are not counted


def demean(a: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract each group's mean (works on 1-D or 2-D arrays)."""
    a = np.asarray(a, dtype=float)
    _, inv = np.unique(groups, return_inverse=True)
    if a.ndim == 1:
        return a - (np.bincount(inv, a) / np.bincount(inv))[inv]
    sums = np.zeros((inv.max() + 1, a.shape[1]))
    np.add.at(sums, inv, a)
    return a - (sums / np.bincount(inv)[:, None])[inv]


def within_ols(y, X, authors) -> dict:
    """Within-author OLS of y on the columns of X with author-clustered CR1 standard errors (beta, se, p per column)."""
    X = np.asarray(X, dtype=float).reshape(len(y), -1)
    yd, Xd = demean(y, authors), demean(X, authors)
    keep = Xd.std(axis=0) > 0
    Xd = Xd[:, keep]
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    beta = XtX_inv @ Xd.T @ yd
    e = yd - Xd @ beta
    _, ca = np.unique(authors, return_inverse=True)
    score = np.zeros((ca.max() + 1, Xd.shape[1]))
    np.add.at(score, ca, Xd * e[:, None])
    G, N, K = ca.max() + 1, len(y), Xd.shape[1] + len(np.unique(authors))
    V = XtX_inv @ (score.T @ score) @ XtX_inv * G / (G - 1) * (N - 1) / max(N - K, 1)
    se = np.sqrt(np.diag(V))
    out_b, out_se = np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan)
    out_b[keep], out_se[keep] = beta, se
    p = 2 * st.t.sf(np.abs(out_b / out_se), df=G - 1)
    return {"beta": out_b, "se": out_se, "p": p}


def effect(y, x, authors) -> dict:
    """One question's within-author effect (x is P(yes); counted as yes at >= 0.5)."""
    xb = (np.asarray(x) >= YES).astype(float)
    r = within_ols(y, xb[:, None], authors)
    return {"share": float(xb.mean()), "beta": float(r["beta"][0]), "se": float(r["se"][0]), "p": float(r["p"][0])}


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1)
    q[ok] = out
    return q


def cv_splits(folds: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """(fit rows, validation rows) for each fold; folds hold whole authors."""
    return [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in np.unique(folds)]


def bounded_fit(Xd: np.ndarray, yd: np.ndarray, sign: np.ndarray, lam: float) -> np.ndarray:
    """Least squares with each weight held to its sign (+1: >= 0, -1: <= 0) and a ridge (L2) penalty."""
    lo, hi = np.where(sign > 0, 0.0, -np.inf), np.where(sign > 0, np.inf, 0.0)
    if lam > 0:
        Xd = np.vstack([Xd, np.sqrt(lam) * np.eye(Xd.shape[1])])
        yd = np.r_[yd, np.zeros(Xd.shape[1])]
    return lsq_linear(Xd, yd, bounds=(lo, hi)).x


def oof_predictions(X, y, authors, folds, sign, lam) -> np.ndarray:
    """Out-of-fold scores, each centred on its own fit's average post (as the dashboard scores a draft)."""
    Xd, yd = demean(X, authors), demean(y, authors)
    out = np.zeros(len(y))
    for fit, val in cv_splits(folds):
        b = bounded_fit(Xd[fit], yd[fit], sign, lam)
        out[val] = (X[val] - X[fit].mean(axis=0)) @ b
    return out


class Pairs:
    """Same-author post pairs whose label differs by >= MIN_GAP, for fast per-author pairwise accuracy."""

    def __init__(self, y: np.ndarray, authors: np.ndarray):
        I, J, A = [], [], []
        codes, self.names = pd.factorize(authors)
        for a in range(len(self.names)):
            i = np.where(codes == a)[0]
            ii, jj = np.triu_indices(len(i), k=1)
            keep = np.abs(y[i[ii]] - y[i[jj]]) >= MIN_GAP
            I.append(i[ii][keep]), J.append(i[jj][keep]), A.append(np.full(keep.sum(), a))
        self.i, self.j, self.a = np.concatenate(I), np.concatenate(J), np.concatenate(A)
        self.sy = np.sign(y[self.i] - y[self.j])
        self.n = np.bincount(self.a, minlength=len(self.names))
        self.has = self.n > 0

    def per_author(self, pred: np.ndarray) -> np.ndarray:
        dp = pred[self.i] - pred[self.j]
        hit = (np.sign(dp) == self.sy) * 1.0 + (dp == 0) * 0.5
        return np.bincount(self.a, weights=hit, minlength=len(self.names))[self.has] / self.n[self.has]


def pairwise_by_author(y: np.ndarray, pred: np.ndarray, authors: np.ndarray, min_gap: float = MIN_GAP) -> pd.Series:
    """Per-author pairwise accuracy, indexed by author (ties in the prediction count half)."""
    y, pred, authors = np.asarray(y), np.asarray(pred), np.asarray(authors)
    out = {}
    for a in np.unique(authors):
        i = np.where(authors == a)[0]
        dy = y[i][:, None] - y[i][None, :]
        dp = pred[i][:, None] - pred[i][None, :]
        mask = np.triu(np.abs(dy) >= min_gap, k=1)
        if mask.any():
            out[a] = float(((np.sign(dy) == np.sign(dp)) & (dp != 0))[mask].mean() + 0.5 * (dp == 0)[mask].mean())
    return pd.Series(out)


def bootstrap_ci(per_author: pd.Series, baseline: pd.Series | None = None, n: int = 2000, seed: int = 0) -> dict:
    """95% range of the mean over authors, resampling authors. With `baseline`, the range of the paired difference."""
    s = per_author if baseline is None else (per_author - baseline.reindex(per_author.index))
    v = s.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return {"mean": round(float(v.mean()), 4), "ci95": [round(float(q), 4) for q in np.quantile(means, [0.025, 0.975])]}
