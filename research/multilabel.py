"""Same questions, different labels: which content properties drive reactions, comments, reposts and the mix.

Usage:
    uv run python research/multilabel.py effects        # single-question effects for every label (fast)
    uv run python research/multilabel.py fit LABEL      # searched 5 and 10-question scorecard for one label
    uv run python research/multilabel.py combine        # cross-label accuracy table and summary

No Jev calls: every label reuses the answers already stored for all 15,331 posts (173 Jev questions
and 15 text checks), plus post length.

Labels (higher is always better; counts compared with the author's local baseline, as for reactions):
  reactions      log((reactions + 2) / (baseline + 2)), the scorecard's label
  comments       log((comments + 1) / (baseline + 1))
  reposts        log((reposts + 1) / (baseline + 1))
  comment_share  log((comments + 1) / (reactions + 2)): comments per reaction ("starts a conversation")
  repost_share   log((reposts + 1) / (reactions + 2)): reposts per reaction ("worth passing on")
  hit            1 if reactions >= 2x the author's usual

The share labels are not divided by the author's usual share: every effect and accuracy here compares
posts by the same author, so the author's usual level cancels out.

Method per label, the same as for reactions:
  effects   within-author regression on yes (P >= 0.5) vs no, train authors; BH q < 0.05 passes;
            confirmed if the held-out effect has the same sign (one-sided BH q < 0.05 among those passed)
  scorecard candidates = questions that passed on train and are in at least 10% of train posts; signs from
            train; length always included, its sign from train; greedy search + swaps by out-of-fold pairwise
            accuracy for 5, then 10 (starting from the 5); weights by sign-bounded ridge (lambda 10, length
            capped at 120 words); each scorecard tested once on held-out authors, on every label

Writes research/results/multilabel_effects.csv, multilabel_fit_<label>.json, multilabel.json (statistics only).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from outcomes import add_outcomes  # noqa: E402
from joint import frame  # noqa: E402
from scorecard import DIRS, bounded_fit, length_col, oof_predictions  # noqa: E402
from stats import PROCESSED, RESULTS, YES, bh, demean, effect, within_ols  # noqa: E402
from subset import Pairs  # noqa: E402

from linkedin_analysis.model import bootstrap_ci, pairwise_by_author  # noqa: E402

LABELS = {
    "reactions": "Reactions vs usual",
    "comments": "Comments vs usual",
    "reposts": "Reposts vs usual",
    "comment_share": "Comments per reaction",
    "repost_share": "Reposts per reaction",
    "hit": "Hit (2x usual reactions)",
}
BINARY = {"hit"}
CAP, LAM, COMMON = 120, 10.0, 0.10
SIZES = [5, 10, 15, 20]
LAMS = [0.0, 3.0, 10.0, 30.0, 100.0]  # ridge strengths tried for each final set, by train CV
LENGTH = "length"  # log(min(words, 120)); its effect is reported per doubling of words


def data() -> tuple[pd.DataFrame, list[str]]:
    df = add_outcomes(frame(DIRS))
    questions = pd.read_csv(PROCESSED / "jev" / "jev_questions.csv")
    jev = questions.loc[questions["posts_answered"] == len(df), "id"].tolist()
    text = [c for c in df.columns if c.startswith("text.")]
    pool = [c for c in jev + text if c in df.columns]
    assert df[pool].notna().all().all() and len(df) == 15331
    # add_outcomes already made comments / reposts vs usual (same local-baseline rule, +1 smoothing)
    df = df.rename(columns={"reactions": "n_reactions"})
    df["reactions"] = df["lift"]
    raw_c, raw_r = df["n_comments"], df["n_reposts"]
    df["comment_share"] = np.log((raw_c + 1) / (df["n_reactions"] + 2))
    df["repost_share"] = np.log((raw_r + 1) / (df["n_reactions"] + 2))
    df["hit"] = (df["reactions"] >= np.log(2)).astype(float)
    df[LENGTH] = length_col(df["words"], CAP)
    return df, pool


def prepare() -> tuple[pd.DataFrame, list[str]]:
    df, pool = data()
    # the posts' sorting by author/time from add_outcomes is kept; split as in splits.parquet
    return df, pool


# ------------------------------------------------------------------ effects

def effects(df: pd.DataFrame, pool: list[str]) -> pd.DataFrame:
    q = pd.read_csv(PROCESSED / "jev" / "jev_questions.csv").set_index("id")
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    rows = []
    for c in pool + [LENGTH]:
        for lab in LABELS:
            if c == LENGTH:  # continuous: per doubling of words (log2 scale)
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
    res["question"] = res["id"].map(lambda i: q["name"].get(i, i) if i in q.index else i)
    is_q = res["id"] != LENGTH
    res["train_q"] = np.nan
    res.loc[is_q, "train_q"] = res[is_q].groupby("label")["train_p"].transform(bh)
    res["passed"] = is_q & (res["train_q"] < 0.05)
    res["test_q"] = np.nan
    for lab, g in res[res["passed"]].groupby("label"):
        res.loc[g.index, "test_q"] = bh(g["test_p_one_sided"])
    res["confirmed"] = res["passed"] & (res["test_q"] < 0.05)
    binary = res["label"].isin(BINARY)
    for k in ("train", "test", "all"):  # readable effect: multiplier, or percentage points for 0/1 labels
        res[f"{k}_effect"] = np.where(binary, 100 * res[f"{k}_beta"], np.exp(res[f"{k}_beta"]))
    return res


# ------------------------------------------------------------------ scorecards

def search(k, A, L, y, au, folds, sign, lsign, start=None):
    pairs = Pairs(y, au)

    def cv(cols):
        s = np.r_[sign[cols], lsign]
        return float(pairs.per_author(oof_predictions(np.column_stack([A[:, cols], L]), y, au, folds, s, LAM)).mean())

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


def fit(lab: str, all_questions: bool = False) -> None:
    """Search the best 5..20 questions for one label. all_questions: choose from all 188 questions (each with the
    sign of its train effect), not only those that passed for this label and are in at least 10% of posts."""
    df, pool = prepare()
    eff = pd.read_csv(RESULTS / "multilabel_effects.csv")
    e = eff[eff["label"] == lab].set_index("id")
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    cand = list(pool) if all_questions else [c for c in pool if e.loc[c, "passed"] and e.loc[c, "train_share"] >= COMMON]
    sign = np.array([np.sign(e.loc[c, "train_beta"]) or 1.0 for c in cand])
    lsign = float(np.sign(e.loc[LENGTH, "train_beta"])) or 1.0
    y, au, folds = tr[lab].to_numpy(), tr["author"].to_numpy(), tr["fold"].to_numpy()
    A, L = tr[cand].to_numpy(float), tr[LENGTH].to_numpy()
    out = {"label": lab, "candidates": len(cand), "passed": int(e["passed"].sum()), "length_sign": lsign, "sizes": {}}
    print(f"{lab}: {out['passed']} passed, {len(cand)} common candidates", flush=True)
    path = RESULTS / (f"multilabel_all_{lab}.json" if all_questions else f"multilabel_fit_{lab}.json")
    saved = json.loads(path.read_text())["sizes"] if path.exists() else {}
    pairs = Pairs(y, au)
    chosen = []
    for k in SIZES:
        if str(k) in saved:  # the search is deterministic: reuse a set already found
            chosen = [cand.index(i["id"]) for i in saved[str(k)]["items"]]
            cvacc = saved[str(k)]["cv_pairwise"]
        else:
            chosen, cvacc = search(min(k, len(cand)), A, L, y, au, folds, sign, lsign, start=chosen)
        cols = [cand[i] for i in chosen]
        X = np.column_stack([tr[cols].to_numpy(float), L])
        s = np.r_[sign[chosen], lsign]
        cv_lam = {lam: float(pairs.per_author(oof_predictions(X, y, au, folds, s, lam)).mean()) for lam in LAMS}
        lam = max(cv_lam, key=lambda v: (round(cv_lam[v], 4), v))  # ties: more shrinkage
        o = oof_predictions(X, y, au, folds, s, lam)
        shrink = float(within_ols(y, o, au)["beta"][0])
        beta = bounded_fit(demean(X, au), demean(y, au), s, lam) * shrink
        Xt = np.column_stack([te[cols].to_numpy(float), te[LENGTH].to_numpy()])
        score = (Xt - X.mean(axis=0)) @ beta
        out["sizes"][str(k)] = {"cv_pairwise": round(cvacc, 4), "shrink": round(shrink, 4), "ridge": lam,
                                "cv_by_ridge": {str(v): round(a, 4) for v, a in cv_lam.items()},
                                "cv_tuned": round(cv_lam[lam], 4),
                                "nonzero": int((np.abs(beta[:-1]) > 1e-3).sum()),
                                "items": [{"id": c, "question": e.loc[c, "question"], "weight": round(float(w), 4),
                                           "train_share": round(float(e.loc[c, "train_share"]), 4)}
                                          for c, w in zip(cols, beta[:-1])],
                                "length_per_doubling": round(float(beta[-1] * np.log(2)), 4),
                                "test_score": [round(float(v), 5) for v in score]}
        print(f"  {k}: cv {cvacc:.4f}  tuned ridge {lam} cv {cv_lam[lam]:.4f}  " + ", ".join(cols), flush=True)
        path.write_text(json.dumps(out | {"sizes": saved | out["sizes"]}))


# ------------------------------------------------------------------ combine

def combine() -> None:
    df, pool = prepare()
    te = df[df["split"] == "test"].reset_index(drop=True)
    at = te["author"].to_numpy()
    fits = {lab: json.loads((RESULTS / f"multilabel_fit_{lab}.json").read_text()) for lab in LABELS}
    per = {}  # per[(scorecard label, size)][evaluated label] = per-author accuracy
    for lab, f in fits.items():
        for k, s in f["sizes"].items():
            sc = np.array(s["test_score"])
            per[(lab, k)] = {m: pairwise_by_author(te[m].to_numpy(), sc, at) for m in LABELS}
    length_only = {m: pairwise_by_author(te[m].to_numpy(), te[LENGTH].to_numpy() * fits[m]["length_sign"], at)
                   for m in LABELS}
    summary = {"posts": len(df), "test_posts": len(te), "pool": len(pool), "labels": LABELS, "scorecards": {},
               "cross_accuracy_10": {}, "label_corr_within_author": {}}
    for lab in LABELS:
        f = fits[lab]
        row = {"passed": f["passed"], "candidates": f["candidates"], "length_sign": f["length_sign"],
               "length_only_test": round(float(length_only[lab].mean()), 4)}
        for k, s in f["sizes"].items():
            own, react = per[(lab, k)][lab], per[("reactions", k)][lab]
            row[k] = {"cv": s["cv_pairwise"], "cv_tuned": s.get("cv_tuned"), "ridge": s.get("ridge"),
                      "nonzero": s.get("nonzero"),
                      "test": round(float(own.mean()), 4), "test_ci95": bootstrap_ci(own)["ci95"],
                      "vs_reactions_scorecard": bootstrap_ci(own, react) if lab != "reactions" else None,
                      "vs_length_only": bootstrap_ci(own, length_only[lab]),
                      "items": s["items"], "length_per_doubling": s["length_per_doubling"]}
        # best size of 20 or fewer, chosen on train CV only: the smallest within 0.1 point of the best
        cvs = {k: f["sizes"][k]["cv_tuned"] for k in f["sizes"]}
        top = max(cvs.values())
        best = min((k for k in cvs if cvs[k] >= top - 0.001), key=int)
        row["best_size"] = best
        if lab in BINARY:  # ordinary ROC AUC over all held-out posts, for reference
            from sklearn.metrics import roc_auc_score
            row["pooled_roc_auc"] = {k: round(float(roc_auc_score(te[lab], f["sizes"][k]["test_score"])), 4)
                                     for k in f["sizes"]}
        summary["scorecards"][lab] = row
        summary["cross_accuracy_10"][lab] = {m: round(float(per[(lab, "10")][m].mean()), 4) for m in LABELS}
    D = pd.DataFrame({m: demean(df[m].to_numpy(), df["author"].to_numpy()) for m in LABELS})
    summary["label_corr_within_author"] = D.corr(method="spearman").round(3).to_dict()
    summary["label_stats"] = {
        "zero_comments": round(float((df["n_comments"] == 0).mean()), 4),
        "zero_reposts": round(float((df["n_reposts"] == 0).mean()), 4),
        "hit_rate": round(float(df["hit"].mean()), 4)}
    (RESULTS / "multilabel.json").write_text(json.dumps(summary, indent=1))
    for lab, v in summary["scorecards"].items():
        print(f"\n{lab}: best size {v['best_size']} (length only {v['length_only_test']})")
        for k in sorted((k for k in v if k.isdigit()), key=int):
            x = v[k]
            print(f"  {k:>2}: nonzero {x['nonzero']:>2} ridge {x['ridge']:>5}  cv {x['cv_tuned']:.4f}  "
                  f"test {x['test']:.4f} {x['test_ci95']}" + (f"  pooled ROC {v['pooled_roc_auc'][k]}" if "pooled_roc_auc" in v else ""))
    print(pd.DataFrame(summary["cross_accuracy_10"]).T.to_string())


def combine_all() -> None:
    """Held-out pairwise accuracy of each label's best 5..20 questions chosen from all questions."""
    df, _ = prepare()
    te = df[df["split"] == "test"].reset_index(drop=True)
    at = te["author"].to_numpy()
    out = {}
    for lab in LABELS:
        f = json.loads((RESULTS / f"multilabel_all_{lab}.json").read_text())
        ref = json.loads((RESULTS / f"multilabel_fit_{lab}.json").read_text())["sizes"]["10"]
        ref_per = pairwise_by_author(te[lab].to_numpy(), np.array(ref["test_score"]), at)
        length_only = pairwise_by_author(te[lab].to_numpy(), te[LENGTH].to_numpy() * f["length_sign"], at)
        cvs = {k: s["cv_tuned"] for k, s in f["sizes"].items()}
        top = max(cvs.values())
        best = min((k for k in cvs if cvs[k] >= top - 0.001), key=int)  # smallest within 0.1 point of the best CV
        row = {"best_size": best, "length_only_test": round(float(length_only.mean()), 4),
               "restricted_10_test": round(float(ref_per.mean()), 4), "sizes": {}}
        for k, s in sorted(f["sizes"].items(), key=lambda t: int(t[0])):
            per = pairwise_by_author(te[lab].to_numpy(), np.array(s["test_score"]), at)
            row["sizes"][k] = {"nonzero": s["nonzero"], "ridge": s["ridge"], "cv": s["cv_tuned"],
                               "test": round(float(per.mean()), 4), "test_ci95": bootstrap_ci(per)["ci95"],
                               "vs_restricted_10": bootstrap_ci(per, ref_per), "items": s["items"],
                               "length_per_doubling": s["length_per_doubling"]}
        out[lab] = row
        print(f"\n{lab}: best size {best}; length only {row['length_only_test']}, earlier 10 {row['restricted_10_test']}")
        for k, x in row["sizes"].items():
            d = x["vs_restricted_10"]
            print(f"  {k:>2}: questions with weight {x['nonzero']:>2}, ridge {x['ridge']:>5}, cv {x['cv']:.4f}, "
                  f"test {x['test']:.4f} {x['test_ci95']}, vs earlier 10 {d['mean']:+.4f} {d['ci95']}")
    (RESULTS / "multilabel_all.json").write_text(json.dumps(out, indent=1))


def tfidf() -> None:
    """TF-IDF words + ridge baseline for every label: train out-of-fold and held-out pairwise accuracy."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.pipeline import make_pipeline

    from linkedin_analysis.model import cv_splits

    df, _ = prepare()
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    au, at, folds = tr["author"].to_numpy(), te["author"].to_numpy(), tr["fold"].to_numpy()
    alphas = np.logspace(-1, 4, 16)
    vec = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)  # noqa: E731
    out = {}
    for lab in LABELS:
        y = demean(tr[lab].to_numpy(), au)  # within author, like the scorecards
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
    (RESULTS / "multilabel_tfidf.json").write_text(json.dumps(out))


DEFINITIONS = {
    "reactions": "log((reactions + 2) / (usual + 2)), usual = median reactions of the author's 12 posts nearest in time",
    "comments": "log((comments + 1) / (usual + 1)), usual = median comments of the author's 12 posts nearest in time",
    "reposts": "log((reposts + 1) / (usual + 1)), usual = median reposts of the author's 12 posts nearest in time",
    "comment_share": "log((comments + 1) / (reactions + 2)): comments per reaction",
    "repost_share": "log((reposts + 1) / (reactions + 2)): reposts per reaction",
    "hit": "1 if reactions are at least 2x the author's usual, else 0",
}


def dashboard_data() -> None:
    """Statistics the dashboard's Pipeline and Scorecard tabs show (no post text, no per-post data)."""
    from linkedin_analysis.data import load_all

    raw = load_all()
    df, pool = prepare()
    te = df[df["split"] == "test"].reset_index(drop=True)
    at = te["author"].to_numpy()
    tf = json.loads((RESULTS / "multilabel_tfidf.json").read_text())
    q = pd.read_csv(PROCESSED / "jev" / "jev_questions.csv")
    out = {
        "raw": {"posts": len(raw), "authors": int(raw["author"].nunique()),
                "first": str(raw["posted"].min().date()), "last": str(raw["posted"].max().date()),
                "bands": raw["band"].value_counts().to_dict() if "band" in raw else {},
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
        "labels": {},
    }
    for lab, name in LABELS.items():
        f = json.loads((RESULTS / f"multilabel_all_{lab}.json").read_text())
        cvs = {k: v["cv_tuned"] for k, v in f["sizes"].items()}
        best = min((k for k in cvs if cvs[k] >= max(cvs.values()) - 0.001), key=int)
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
            "name": name, "definition": DEFINITIONS[lab], "binary": lab in BINARY, "best_size": best,
            "stats": ({"rate": round(float(y.mean()), 4)} if lab in BINARY else
                      {"median": round(float(y.median()), 3), "p10": round(float(y.quantile(0.1)), 3),
                       "p90": round(float(y.quantile(0.9)), 3)}),
            "tfidf": {k: tf[lab][k] for k in ("ridge_alpha", "cv", "test", "test_ci95")},
            "sizes": sizes}
    (RESULTS / "dashboard_labels.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "labels"}, indent=1))
    for lab, v in out["labels"].items():
        b = v["sizes"][v["best_size"]]
        print(f"{lab}: best {v['best_size']} ({b['questions']} q) cv {b['cv']} test {b['test']}  "
              f"tfidf cv {v['tfidf']['cv']} test {v['tfidf']['test']}  diff {b['vs_tfidf']}")


KIND = {"reactions": "count", "comments": "count", "reposts": "count",
        "comment_share": "ratio", "repost_share": "ratio", "hit": "binary"}
BUNDLE = PROCESSED / "research" / "label_scorecards.json"


def bundle() -> None:
    """What the dashboard needs to score a draft on every label (data/processed, not committed: has Jev questions).

    Per label: the chosen set's weights (already shrunk), every input's train mean, and a calibration fitted on train
    out-of-fold scores only: count labels exp(a + b*score) = x the author's usual; ratio labels the same on the label
    relative to the author's own average (x the author's usual mix); hit a logistic fit (chance of a hit)."""
    from sklearn.linear_model import LogisticRegression

    df, _ = prepare()
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    au, folds = tr["author"].to_numpy(), tr["fold"].to_numpy()
    shown = json.loads((RESULTS / "dashboard_labels.json").read_text())["labels"]
    q = pd.read_csv(PROCESSED / "jev" / "jev_questions.csv").set_index("id")
    out = {"length_cap": CAP, "labels": {}, "features": []}
    union = []
    for lab in LABELS:
        f = json.loads((RESULTS / f"multilabel_all_{lab}.json").read_text())
        best = shown[lab]["best_size"]
        s = f["sizes"][best]
        cols = [i["id"] for i in s["items"]]
        w = np.array([i["weight"] for i in s["items"]] + [s["length_per_doubling"] / np.log(2)])
        X = np.column_stack([tr[cols].to_numpy(float), tr[LENGTH].to_numpy()])
        means = X.mean(axis=0)
        # recompute the out-of-fold scores exactly as fit() did, for the calibration
        e = pd.read_csv(RESULTS / "multilabel_effects.csv").query("label == @lab").set_index("id")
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
        train_scores = (X - means) @ w
        keep = [c for c, wt in zip(cols, w[:-1]) if abs(wt) > 1e-3]
        out["labels"][lab] = {
            "name": LABELS[lab], "kind": kind, "size": best, "questions": len(keep),
            "test_accuracy": shown[lab]["sizes"][best]["test"], "cv_accuracy": shown[lab]["sizes"][best]["cv"],
            "items": [{"id": c, "weight": float(wt), "mean": float(mu)} for c, wt, mu in zip(cols, w[:-1], means[:-1])
                      if abs(wt) > 1e-3],
            "length": {"weight": float(w[-1]), "mean": float(means[-1])},
            "calibration": cal,
            "train_score_quantiles": [float(v) for v in np.quantile(train_scores, np.linspace(0, 1, 101))]}
        union += [c for c in keep if c not in union]
        print(f"{lab}: size {best}, {len(keep)} questions, calibration {cal}", flush=True)
    jev = [c for c in union if not c.startswith("text.")]
    out["features"] = [{"id": c, "question": q.loc[c, "question"], "definition": q.loc[c, "definition"],
                        "yes_example": q.loc[c, "yes_example"], "no_example": q.loc[c, "no_example"]} for c in jev]
    out["union"] = union
    BUNDLE.write_text(json.dumps(out, indent=1))
    print(f"union: {len(union)} questions ({len(jev)} Jev, {len(union) - len(jev)} text checks); wrote {BUNDLE}")


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "effects":
        df, pool = prepare()
        print(f"{len(df)} posts, {len(pool)} questions, {len(LABELS)} labels", flush=True)
        res = effects(df, pool)
        res.round(5).to_csv(RESULTS / "multilabel_effects.csv", index=False)
        print(res.groupby("label")[["passed", "confirmed"]].sum().astype(int).to_string())
    elif cmd == "fit":
        fit(sys.argv[2])
    elif cmd == "fitall":
        fit(sys.argv[2], all_questions=True)
    elif cmd == "combine":
        combine()
    elif cmd == "combineall":
        combine_all()
    elif cmd == "tfidf":
        tfidf()
    elif cmd == "dashboard":
        dashboard_data()
    elif cmd == "bundle":
        bundle()


if __name__ == "__main__":
    main()
