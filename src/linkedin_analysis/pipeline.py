"""The six-label pipeline: which content drives reactions, comments, reposts and the mix, and one scorecard per label.

Inputs: data/raw (posts), data/jev (Jev's answers and questions), data/derived/labels.parquet and splits.parquet.
No Jev calls. Run the steps with scripts/run_labels.py.

Labels (higher is always better; counts compared with the author's local baseline = median of their 12 posts
nearest in time, excluding the post):
  reactions      log((reactions + 2) / (baseline + 2))
  comments       log((comments + 1) / (baseline + 1))
  reposts        log((reposts + 1) / (baseline + 1))
  comment_share  log((comments + 1) / (reactions + 2)): comments per reaction
  repost_share   log((reposts + 1) / (reactions + 2)): reposts per reaction
  hit            1 if reactions >= 2x the author's usual

Questions: the 173 Jev questions answered for every post and 15 text checks (188), plus post length
log(min(words, 120)). Every comparison is within author; train authors (5 folds) choose everything, and
held-out authors are scored once.

Steps
  effects    each question alone, per label: train effect, BH q < 0.05 passes, confirmed if the held-out
             effect has the same sign (one-sided BH among those passed)
  search     per label: best 5, 10, 15, 20 questions from all 188 (each with the sign of its train effect) by
             greedy forward selection + swaps on out-of-fold pairwise accuracy; ridge strength by CV for each set
  tfidf      TF-IDF words + ridge baseline per label, fitted and tested the same way
  keywords   the same TF-IDF limited to 10, 20 or 50 keywords (most frequent, or most predictive per label)
  dashboard  results/dashboard.json: the chosen size per label (smallest within 0.1 point of the best CV),
             held-out accuracy with 95% range, the TF-IDF comparison, and dataset statistics
  bundle     data/derived/label_scorecards.json: what the dashboard needs to score a draft
"""

import json

import numpy as np
import pandas as pd

from .data import load_all
from .labels import local_baseline
from .paths import DERIVED, JEV_ANSWERS, JEV_QUESTIONS, RESULTS
from .stats import (YES, Pairs, bh, bootstrap_ci, bounded_fit, cv_splits, demean, effect, oof_predictions,
                    pairwise_by_author, within_ols)
from .textchecks import text_checks

LABELS = {
    "reactions": "Reactions vs usual",
    "comments": "Comments vs usual",
    "reposts": "Reposts vs usual",
    "comment_share": "Comments per reaction",
    "repost_share": "Reposts per reaction",
    "hit": "Hit (2x usual reactions)",
}
KIND = {"reactions": "count", "comments": "count", "reposts": "count",
        "comment_share": "ratio", "repost_share": "ratio", "hit": "binary"}
DEFINITIONS = {
    "reactions": "log((reactions + 2) / (usual + 2)), usual = median reactions of the author's 12 posts nearest in time",
    "comments": "log((comments + 1) / (usual + 1)), usual = median comments of the author's 12 posts nearest in time",
    "reposts": "log((reposts + 1) / (usual + 1)), usual = median reposts of the author's 12 posts nearest in time",
    "comment_share": "log((comments + 1) / (reactions + 2)): comments per reaction",
    "repost_share": "log((reposts + 1) / (reactions + 2)): reposts per reaction",
    "hit": "1 if reactions are at least 2x the author's usual, else 0",
}
CAP = 120  # words; length enters as log(min(words, CAP))
SEARCH_LAMBDA = 10.0  # ridge strength used while searching
LAMS = [0.0, 3.0, 10.0, 30.0, 100.0]  # ridge strengths tried for each final set, by train CV
SIZES = [5, 10, 15, 20]
WINDOW = 12  # posts in the author's local baseline
LENGTH = "length"
BUNDLE = DERIVED / "label_scorecards.json"


def length_col(words: pd.Series, cap: int = CAP) -> np.ndarray:
    return np.log(np.minimum(words, cap)).to_numpy(float)


# ------------------------------------------------------------------ data

def prepare() -> tuple[pd.DataFrame, list[str]]:
    """One row per labelled post (sorted by author, time): labels, split, fold, every answer, text checks, length.
    Returns the frame and the 188 questions every post has."""
    labels = pd.read_parquet(DERIVED / "labels.parquet")[["urn", "author", "band", "lift", "reactions", "baseline"]]
    splits = pd.read_parquet(DERIVED / "splits.parquet")[["author", "split", "fold"]]
    raw = load_all()
    df = (labels.merge(splits, on="author")
          .merge(raw[["urn", "body", "media", "words"]], on="urn")
          .merge(pd.read_parquet(JEV_ANSWERS).drop(columns=["author", "split"]), on="urn")
          .reset_index(drop=True))
    df = pd.concat([df, text_checks(df["body"])], axis=1)
    df = df.merge(raw[["urn", "comments", "reposts", "posted"]].rename(
        columns={"comments": "n_comments", "reposts": "n_reposts"}), on="urn")
    df = df.sort_values(["author", "posted", "urn"]).reset_index(drop=True)
    for name, col in [("comments", "n_comments"), ("reposts", "n_reposts")]:
        base = df.groupby("author", sort=False)[col].transform(lambda s: local_baseline(s.to_numpy(), WINDOW))
        df[name] = np.log((df[col] + 1) / (base + 1))
    df = df.rename(columns={"reactions": "n_reactions"})
    df["reactions"] = df["lift"]
    df["comment_share"] = np.log((df["n_comments"] + 1) / (df["n_reactions"] + 2))
    df["repost_share"] = np.log((df["n_reposts"] + 1) / (df["n_reactions"] + 2))
    df["hit"] = (df["reactions"] >= np.log(2)).astype(float)
    df[LENGTH] = length_col(df["words"])

    q = pd.read_csv(JEV_QUESTIONS)
    jev = q.loc[q["posts_answered"] == len(df), "id"].tolist()
    pool = jev + [c for c in df.columns if c.startswith("text.")]
    assert df[pool].notna().all().all(), "every post must have every question"
    return df, pool


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (df[df["split"] == "train"].reset_index(drop=True), df[df["split"] == "test"].reset_index(drop=True))


# ------------------------------------------------------------------ effects

def effects(df: pd.DataFrame, pool: list[str]) -> pd.DataFrame:
    """Each question alone, per label (and length per doubling of words): train, held-out and all-author effects."""
    names = pd.read_csv(JEV_QUESTIONS).set_index("id")["name"]
    tr, te = split(df)
    rows = []
    for c in pool + [LENGTH]:
        for lab in LABELS:
            if c == LENGTH:
                r = [within_ols(g[lab].to_numpy(), g[LENGTH].to_numpy() / np.log(2), g["author"].to_numpy())
                     for g in (tr, te, df)]
                a, b, al = ({"beta": x["beta"][0], "se": x["se"][0], "p": x["p"][0]} for x in r)
                share = np.nan
            else:
                a, b, al = (effect(g[lab].to_numpy(), g[c].to_numpy(), g["author"].to_numpy()) for g in (tr, te, df))
                share = (tr[c] >= YES).mean()
            one = b["p"] / 2 if np.sign(b["beta"]) == np.sign(a["beta"]) else 1 - b["p"] / 2
            rows.append({"id": c, "label": lab, "train_share": share, "train_beta": a["beta"], "train_se": a["se"],
                         "train_p": a["p"], "test_beta": b["beta"], "test_p_one_sided": one,
                         "all_beta": al["beta"], "all_se": al["se"]})
    res = pd.DataFrame(rows)
    res["question"] = res["id"].map(lambda i: names.get(i, i))
    is_q = res["id"] != LENGTH
    res["train_q"] = np.nan
    res.loc[is_q, "train_q"] = res[is_q].groupby("label")["train_p"].transform(bh)
    res["passed"] = is_q & (res["train_q"] < 0.05)
    res["test_q"] = np.nan
    for _, g in res[res["passed"]].groupby("label"):
        res.loc[g.index, "test_q"] = bh(g["test_p_one_sided"])
    res["confirmed"] = res["passed"] & (res["test_q"] < 0.05)
    binary = res["label"].map(KIND) == "binary"
    for k in ("train", "test", "all"):  # readable effect: multiplier, or percentage points for 0/1 labels
        res[f"{k}_effect"] = np.where(binary, 100 * res[f"{k}_beta"], np.exp(res[f"{k}_beta"]))
    return res


def load_effects(lab: str) -> pd.DataFrame:
    e = pd.read_csv(RESULTS / "effects.csv")
    return e[e["label"] == lab].set_index("id")


# ------------------------------------------------------------------ per-label search

def _search(k, A, L, y, au, folds, sign, lsign, start=None):
    """Greedy forward selection to k questions, then the best improving swap while any helps (out-of-fold accuracy)."""
    pairs = Pairs(y, au)

    def cv(cols):
        s = np.r_[sign[cols], lsign]
        return float(pairs.per_author(oof_predictions(np.column_stack([A[:, cols], L]), y, au, folds, s,
                                                      SEARCH_LAMBDA)).mean())

    chosen = list(start or [])
    while len(chosen) < k:
        chosen.append(max((c for c in range(A.shape[1]) if c not in chosen), key=lambda c: cv(chosen + [c])))
    cur = cv(chosen)
    for _ in range(10):
        best = (cur, None)
        for pos in range(k):
            for c in range(A.shape[1]):
                if c not in chosen:
                    v = cv(chosen[:pos] + [c] + chosen[pos + 1:])
                    if v > best[0] + 1e-4:
                        best = (v, (pos, c))
        if best[1] is None:
            break
        (pos, c), cur = best[1], best[0]
        chosen[pos] = c
    return chosen, cur


def search(lab: str) -> None:
    """Best 5, 10, 15 and 20 questions for one label, from all questions; writes results/search_<label>.json.
    A size already in that file reuses its question set (the search is deterministic) and is only refitted."""
    df, pool = prepare()
    e = load_effects(lab)
    tr, te = split(df)
    sign = np.array([np.sign(e.loc[c, "train_beta"]) or 1.0 for c in pool])
    lsign = float(np.sign(e.loc[LENGTH, "train_beta"])) or 1.0
    y, au, folds = tr[lab].to_numpy(), tr["author"].to_numpy(), tr["fold"].to_numpy()
    A, L = tr[pool].to_numpy(float), tr[LENGTH].to_numpy()
    path = RESULTS / f"search_{lab}.json"
    saved = json.loads(path.read_text())["sizes"] if path.exists() else {}
    out = {"label": lab, "candidates": len(pool), "passed": int(e["passed"].sum()), "length_sign": lsign, "sizes": {}}
    pairs = Pairs(y, au)
    chosen = []
    for k in SIZES:
        if str(k) in saved:
            chosen = [pool.index(i["id"]) for i in saved[str(k)]["items"]]
            cvacc = saved[str(k)]["cv_pairwise"]
        else:
            chosen, cvacc = _search(k, A, L, y, au, folds, sign, lsign, start=chosen)
        cols = [pool[i] for i in chosen]
        X = np.column_stack([tr[cols].to_numpy(float), L])
        s = np.r_[sign[chosen], lsign]
        cv_lam = {lam: float(pairs.per_author(oof_predictions(X, y, au, folds, s, lam)).mean()) for lam in LAMS}
        lam = max(cv_lam, key=lambda v: (round(cv_lam[v], 4), v))  # ties: more shrinkage
        o = oof_predictions(X, y, au, folds, s, lam)
        shrink = float(within_ols(y, o, au)["beta"][0])
        beta = bounded_fit(demean(X, au), demean(y, au), s, lam) * shrink
        score = (np.column_stack([te[cols].to_numpy(float), te[LENGTH].to_numpy()]) - X.mean(axis=0)) @ beta
        out["sizes"][str(k)] = {"cv_pairwise": round(cvacc, 4), "shrink": round(shrink, 4), "ridge": lam,
                                "cv_by_ridge": {str(v): round(a, 4) for v, a in cv_lam.items()},
                                "cv_tuned": round(cv_lam[lam], 4), "nonzero": int((np.abs(beta[:-1]) > 1e-3).sum()),
                                "items": [{"id": c, "question": e.loc[c, "question"], "weight": round(float(w), 4),
                                           "train_share": round(float(e.loc[c, "train_share"]), 4)}
                                          for c, w in zip(cols, beta[:-1])],
                                "length_per_doubling": round(float(beta[-1] * np.log(2)), 4),
                                "test_score": [round(float(v), 5) for v in score]}
        print(f"  {lab} {k}: cv {cvacc:.4f}, ridge {lam} cv {cv_lam[lam]:.4f}", flush=True)
        path.write_text(json.dumps(out | {"sizes": saved | out["sizes"]}))


def chosen_size(f: dict) -> str:
    """The smallest size within 0.1 point of the best cross-validated accuracy (train only)."""
    cvs = {k: v["cv_tuned"] for k, v in f["sizes"].items()}
    return min((k for k in cvs if cvs[k] >= max(cvs.values()) - 0.001), key=int)


# ------------------------------------------------------------------ TF-IDF baseline

def tfidf() -> None:
    """TF-IDF words + ridge per label, target centred within author: train out-of-fold and held-out accuracy."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.pipeline import make_pipeline

    df, _ = prepare()
    tr, te = split(df)
    au, at, folds = tr["author"].to_numpy(), te["author"].to_numpy(), tr["fold"].to_numpy()
    alphas = np.logspace(-1, 4, 16)
    vec = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)  # noqa: E731
    out = {}
    for lab in LABELS:
        y = demean(tr[lab].to_numpy(), au)
        alpha = float(make_pipeline(vec(), RidgeCV(alphas=alphas, cv=cv_splits(folds))).fit(tr["body"], y)[-1].alpha_)
        oof = np.zeros(len(y))
        for a, b in cv_splits(folds):
            oof[b] = make_pipeline(vec(), Ridge(alpha=alpha)).fit(tr["body"].iloc[a], y[a]).predict(tr["body"].iloc[b])
        pred = make_pipeline(vec(), Ridge(alpha=alpha)).fit(tr["body"], y).predict(te["body"])
        cv = Pairs(tr[lab].to_numpy(), au).per_author(oof)
        per = pairwise_by_author(te[lab].to_numpy(), pred, at)
        out[lab] = {"ridge_alpha": alpha, "cv": round(float(cv.mean()), 4), "test": round(float(per.mean()), 4),
                    "test_ci95": bootstrap_ci(per)["ci95"], "test_score": [round(float(v), 5) for v in pred]}
        print(f"{lab}: alpha {alpha:.1f}  cv {cv.mean():.4f}  test {per.mean():.4f} {out[lab]['test_ci95']}", flush=True)
    (RESULTS / "tfidf.json").write_text(json.dumps(out))


KEYWORD_SIZES = [10, 20, 50]


def _tfidf_vec(**kw):
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, **kw)


def _ridge_cv(X, y, folds):
    from sklearn.linear_model import Ridge, RidgeCV
    a = RidgeCV(alphas=np.logspace(-1, 4, 16), cv=cv_splits(folds)).fit(X, y).alpha_
    return Ridge(alpha=a).fit(X, y)


def _keyword_predict(texts_fit, y_fit, folds_fit, texts_new, k, how):
    """TF-IDF on at most k keywords, chosen on texts_fit only. frequent: the k most frequent terms; selected: the k
    terms with the largest |weight| in a full TF-IDF ridge. Returns predictions for texts_new and {keyword: weight}."""
    if how == "frequent":
        v = _tfidf_vec(max_features=k)
    else:
        full = _tfidf_vec(max_features=50000)
        m = _ridge_cv(full.fit_transform(texts_fit), y_fit, folds_fit)
        names = full.get_feature_names_out()
        v = _tfidf_vec(vocabulary=[names[i] for i in np.argsort(-np.abs(m.coef_))[:k]])
    X = v.fit_transform(texts_fit)
    m = _ridge_cv(X, y_fit, folds_fit)
    return m.predict(v.transform(texts_new)), dict(zip(v.get_feature_names_out(), m.coef_.round(4)))


def tfidf_keywords() -> None:
    """TF-IDF with at most 50 keywords per label, same setting as tfidf() otherwise: 10, 20, 50 keywords, the most
    frequent or the most predictive (chosen inside each CV fold, and on all train authors for the held-out score)."""
    df, _ = prepare()
    tr, te = split(df)
    au, at, folds = tr["author"].to_numpy(), te["author"].to_numpy(), tr["fold"].to_numpy()
    full = json.loads((RESULTS / "tfidf.json").read_text())
    out = {}
    for lab in LABELS:
        y = demean(tr[lab].to_numpy(), au)
        pairs = Pairs(tr[lab].to_numpy(), au)
        full_per = pairwise_by_author(te[lab].to_numpy(), np.array(full[lab]["test_score"]), at)
        out[lab] = {}
        for how in ("frequent", "selected"):
            for k in KEYWORD_SIZES:
                oof = np.zeros(len(y))
                for a, b in cv_splits(folds):
                    oof[b], _ = _keyword_predict(tr["body"].iloc[a], y[a], folds[a], tr["body"].iloc[b], k, how)
                pred, words = _keyword_predict(tr["body"], y, folds, te["body"], k, how)
                per = pairwise_by_author(te[lab].to_numpy(), pred, at)
                out[lab][f"{how}_{k}"] = {
                    "cv": round(float(pairs.per_author(oof).mean()), 4), "test": round(float(per.mean()), 4),
                    "test_ci95": bootstrap_ci(per)["ci95"], "vs_full_tfidf": bootstrap_ci(per, full_per),
                    "keywords": sorted(([w, float(c)] for w, c in words.items()), key=lambda t: -abs(t[1]))}
                print(f"{lab} {how} {k}: cv {out[lab][f'{how}_{k}']['cv']} held-out {out[lab][f'{how}_{k}']['test']}",
                      flush=True)
        (RESULTS / "tfidf_keywords.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ dashboard statistics

def dashboard_data() -> None:
    """results/dashboard.json: what the Pipeline and Scorecard tabs show (statistics only, no post text)."""
    raw = load_all()
    df, pool = prepare()
    _, te = split(df)
    at = te["author"].to_numpy()
    tf = json.loads((RESULTS / "tfidf.json").read_text())
    q = pd.read_csv(JEV_QUESTIONS)
    out = {
        "raw": {"posts": len(raw), "authors": int(raw["author"].nunique()),
                "first": str(raw["posted"].min().date()), "last": str(raw["posted"].max().date()),
                "bands": raw["band"].value_counts().to_dict(),
                "counts": {c: {"median": float(raw[c].median()), "mean": round(float(raw[c].mean()), 2),
                               "zero": round(float((raw[c] == 0).mean()), 4), "max": int(raw[c].max())}
                           for c in ("reactions", "comments", "reposts")}},
        "labeled": {"posts": len(df), "authors": int(df["author"].nunique()),
                    "train_authors": int(df.loc[df["split"] == "train", "author"].nunique()),
                    "train_posts": int((df["split"] == "train").sum()),
                    "test_authors": int(te["author"].nunique()), "test_posts": len(te)},
        "questions": {"jev_all_posts": int((q["posts_answered"] == len(df)).sum()), "jev_total": len(q),
                      "text_checks": sum(c.startswith("text.") for c in pool), "used": len(pool)},
        "text_check_share": {c: round(float((df[c] >= YES).mean()), 4) for c in pool if c.startswith("text.")},
        "label_corr_within_author": pd.DataFrame({m: demean(df[m].to_numpy(), df["author"].to_numpy()) for m in LABELS})
        .corr(method="spearman").round(3).to_dict(),
        "labels": {},
    }
    for lab, name in LABELS.items():
        f = json.loads((RESULTS / f"search_{lab}.json").read_text())
        tf_per = pairwise_by_author(te[lab].to_numpy(), np.array(tf[lab]["test_score"]), at)
        sizes = {}
        for k, v in sorted(f["sizes"].items(), key=lambda t: int(t[0])):
            per = pairwise_by_author(te[lab].to_numpy(), np.array(v["test_score"]), at)
            sizes[k] = {"questions": v["nonzero"], "ridge": v["ridge"], "cv": v["cv_tuned"],
                        "test": round(float(per.mean()), 4), "test_ci95": bootstrap_ci(per)["ci95"],
                        "vs_tfidf": bootstrap_ci(per, tf_per),
                        "items": [i for i in v["items"] if abs(i["weight"]) > 1e-3],
                        "length_per_doubling": v["length_per_doubling"]}
        y = df[lab]
        out["labels"][lab] = {
            "name": name, "definition": DEFINITIONS[lab], "binary": KIND[lab] == "binary", "best_size": chosen_size(f),
            "stats": ({"rate": round(float(y.mean()), 4)} if KIND[lab] == "binary" else
                      {"median": round(float(y.median()), 3), "p10": round(float(y.quantile(0.1)), 3),
                       "p90": round(float(y.quantile(0.9)), 3)}),
            "tfidf": {k: tf[lab][k] for k in ("ridge_alpha", "cv", "test", "test_ci95")},
            "sizes": sizes}
    (RESULTS / "dashboard.json").write_text(json.dumps(out, indent=1))
    for lab, v in out["labels"].items():
        b = v["sizes"][v["best_size"]]
        print(f"{lab}: size {v['best_size']} ({b['questions']} questions) cv {b['cv']} held-out {b['test']}  "
              f"tfidf cv {v['tfidf']['cv']} held-out {v['tfidf']['test']}  difference {b['vs_tfidf']}")


# ------------------------------------------------------------------ dashboard bundle

def bundle() -> None:
    """data/derived/label_scorecards.json: what the dashboard needs to score a draft on every label.

    Per label: the chosen set's weights (already shrunk), every input's train mean, and a calibration fitted on train
    out-of-fold scores only: count labels exp(a + b*score) = x the author's usual; ratio labels the same on the label
    relative to the author's own average (x the author's usual mix); hit a logistic fit (chance of a hit)."""
    from sklearn.linear_model import LogisticRegression

    df, _ = prepare()
    tr, te = split(df)
    au, folds = tr["author"].to_numpy(), tr["fold"].to_numpy()
    shown = json.loads((RESULTS / "dashboard.json").read_text())["labels"]
    q = pd.read_csv(JEV_QUESTIONS).set_index("id")
    out = {"length_cap": CAP, "labels": {}, "features": []}
    union = []
    for lab in LABELS:
        f = json.loads((RESULTS / f"search_{lab}.json").read_text())
        best = shown[lab]["best_size"]
        s = f["sizes"][best]
        cols = [i["id"] for i in s["items"]]
        w = np.array([i["weight"] for i in s["items"]] + [s["length_per_doubling"] / np.log(2)])
        X = np.column_stack([tr[cols].to_numpy(float), tr[LENGTH].to_numpy()])
        means = X.mean(axis=0)
        e = load_effects(lab)
        sign = np.r_[[np.sign(e.loc[c, "train_beta"]) or 1.0 for c in cols], f["length_sign"]]
        y = tr[lab].to_numpy()
        oof = oof_predictions(X, y, au, folds, sign, s["ridge"]) * s["shrink"]
        test = (np.column_stack([te[cols].to_numpy(float), te[LENGTH].to_numpy()]) - means) @ w
        assert np.allclose(test, s["test_score"], atol=1e-3), f"{lab}: recomputed held-out scores differ"
        kind = KIND[lab]
        if kind == "binary":
            m = LogisticRegression(C=1e6).fit(oof[:, None], y)
            cal = {"a": float(m.intercept_[0]), "b": float(m.coef_[0, 0]), "base_rate": float(y.mean())}
        else:
            target = y if kind == "count" else demean(y, au)
            b, a = np.polyfit(oof, target, 1)
            cal = {"a": float(a), "b": float(b)}
        keep = [c for c, wt in zip(cols, w[:-1]) if abs(wt) > 1e-3]
        out["labels"][lab] = {
            "name": LABELS[lab], "kind": kind, "size": best, "questions": len(keep),
            "test_accuracy": shown[lab]["sizes"][best]["test"], "cv_accuracy": shown[lab]["sizes"][best]["cv"],
            "items": [{"id": c, "weight": float(wt), "mean": float(mu)} for c, wt, mu in zip(cols, w[:-1], means[:-1])
                      if abs(wt) > 1e-3],
            "length": {"weight": float(w[-1]), "mean": float(means[-1])},
            "calibration": cal,
            "train_score_quantiles": [float(v) for v in np.quantile((X - means) @ w, np.linspace(0, 1, 101))]}
        union += [c for c in keep if c not in union]
        print(f"{lab}: size {best}, {len(keep)} questions, calibration {cal}", flush=True)
    jev = [c for c in union if not c.startswith("text.")]
    out["features"] = [{"id": c, "question": q.loc[c, "question"], "definition": q.loc[c, "definition"],
                        "yes_example": q.loc[c, "yes_example"], "no_example": q.loc[c, "no_example"]} for c in jev]
    out["union"] = union
    DERIVED.mkdir(parents=True, exist_ok=True)
    BUNDLE.write_text(json.dumps(out, indent=1))
    print(f"union: {len(union)} questions ({len(jev)} Jev, {len(union) - len(jev)} text checks); wrote {BUNDLE}")
