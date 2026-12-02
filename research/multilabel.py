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
SIZES = [5, 10]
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


def fit(lab: str) -> None:
    df, pool = prepare()
    eff = pd.read_csv(RESULTS / "multilabel_effects.csv")
    e = eff[eff["label"] == lab].set_index("id")
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    cand = [c for c in pool if e.loc[c, "passed"] and e.loc[c, "train_share"] >= COMMON]
    sign = np.array([np.sign(e.loc[c, "train_beta"]) for c in cand])
    lsign = float(np.sign(e.loc[LENGTH, "train_beta"])) or 1.0
    y, au, folds = tr[lab].to_numpy(), tr["author"].to_numpy(), tr["fold"].to_numpy()
    A, L = tr[cand].to_numpy(float), tr[LENGTH].to_numpy()
    out = {"label": lab, "candidates": len(cand), "passed": int(e["passed"].sum()), "length_sign": lsign, "sizes": {}}
    print(f"{lab}: {out['passed']} passed, {len(cand)} common candidates", flush=True)
    chosen = []
    for k in SIZES:
        chosen, cvacc = search(min(k, len(cand)), A, L, y, au, folds, sign, lsign, start=chosen)
        cols = [cand[i] for i in chosen]
        X = np.column_stack([tr[cols].to_numpy(float), L])
        s = np.r_[sign[chosen], lsign]
        o = oof_predictions(X, y, au, folds, s, LAM)
        shrink = float(within_ols(y, o, au)["beta"][0])
        beta = bounded_fit(demean(X, au), demean(y, au), s, LAM) * shrink
        Xt = np.column_stack([te[cols].to_numpy(float), te[LENGTH].to_numpy()])
        score = (Xt - X.mean(axis=0)) @ beta
        out["sizes"][str(k)] = {"cv_pairwise": round(cvacc, 4), "shrink": round(shrink, 4),
                                "items": [{"id": c, "question": e.loc[c, "question"], "weight": round(float(w), 4),
                                           "train_share": round(float(e.loc[c, "train_share"]), 4)}
                                          for c, w in zip(cols, beta[:-1])],
                                "length_per_doubling": round(float(beta[-1] * np.log(2)), 4),
                                "test_score": [round(float(v), 5) for v in score]}
        print(f"  {k}: cv {cvacc:.4f}  " + ", ".join(cols), flush=True)
    (RESULTS / f"multilabel_fit_{lab}.json").write_text(json.dumps(out))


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
            row[k] = {"cv": s["cv_pairwise"], "test": round(float(own.mean()), 4), "test_ci95": bootstrap_ci(own)["ci95"],
                      "vs_reactions_scorecard": bootstrap_ci(own, react) if lab != "reactions" else None,
                      "vs_length_only": bootstrap_ci(own, length_only[lab]),
                      "items": s["items"], "length_per_doubling": s["length_per_doubling"]}
        summary["scorecards"][lab] = row
        summary["cross_accuracy_10"][lab] = {m: round(float(per[(lab, "10")][m].mean()), 4) for m in LABELS}
    D = pd.DataFrame({m: demean(df[m].to_numpy(), df["author"].to_numpy()) for m in LABELS})
    summary["label_corr_within_author"] = D.corr(method="spearman").round(3).to_dict()
    summary["label_stats"] = {
        "zero_comments": round(float((df["n_comments"] == 0).mean()), 4),
        "zero_reposts": round(float((df["n_reposts"] == 0).mean()), 4),
        "hit_rate": round(float(df["hit"].mean()), 4)}
    (RESULTS / "multilabel.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("5", "10")} | {
        s: {"cv": v[s]["cv"], "test": v[s]["test"], "ci": v[s]["test_ci95"],
            "vs_react": v[s]["vs_reactions_scorecard"]} for s in ("5", "10")}
        for k, v in summary["scorecards"].items()}, indent=1))
    print(pd.DataFrame(summary["cross_accuracy_10"]).T.to_string())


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
    elif cmd == "combine":
        combine()


if __name__ == "__main__":
    main()
