"""Dashboard tabs: Pipeline (the dataset, labels and every question) and Scorecard (one scorecard per label vs TF-IDF).

Reads research/results/dashboard_labels.json (research/multilabel.py dashboard) and
data/processed/jev/jev_questions.csv (scripts/combine_jev.py).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research" / "results" / "dashboard_labels.json"
QUESTIONS = ROOT / "data" / "processed" / "jev" / "jev_questions.csv"

TEXT_CHECKS = {  # counted from the text with simple rules, no Jev (src/linkedin_analysis/textchecks.py)
    "text.under_80_words": "Is the post under 80 words?",
    "text.over_250_words": "Is the post over 250 words?",
    "text.has_link": "Does the post contain a link (http, www or lnkd.in)?",
    "text.has_hashtag": "Does the post contain a hashtag?",
    "text.three_plus_hashtags": "Does the post contain three or more hashtags?",
    "text.has_emoji": "Does the post contain an emoji?",
    "text.three_plus_emoji": "Does the post contain three or more emoji?",
    "text.has_bullet_or_numbered_list": "Does the post have at least two bullet or numbered lines?",
    "text.first_line_under_60_chars": "Is the first line under 60 characters?",
    "text.first_line_is_question": "Does the first line end with a question mark?",
    "text.first_line_has_number": "Does the first line contain a digit?",
    "text.ends_with_question": "Does the post end with a question mark?",
    "text.has_exclamation": "Does the post contain an exclamation mark?",
    "text.short_paragraphs": "Three or more paragraphs, averaging 20 words or fewer each?",
    "text.single_block": "Is the post one block of text (no blank-line paragraph breaks)?",
}
SOURCES = {"first bank": "First question bank", "research round 1": "Research round 1",
           "research round 2": "Research round 2"}


@st.cache_data
def _load(mtime_data: float, mtime_q: float) -> tuple[dict | None, pd.DataFrame | None]:
    d = json.loads(DATA.read_text()) if DATA.exists() else None
    q = pd.read_csv(QUESTIONS) if QUESTIONS.exists() else None
    return d, q


def load() -> tuple[dict | None, pd.DataFrame | None]:
    """Reloaded when either file is rewritten."""
    m = lambda p: p.stat().st_mtime if p.exists() else 0.0  # noqa: E731
    return _load(m(DATA), m(QUESTIONS))


def question_table(d: dict, q: pd.DataFrame) -> pd.DataFrame:
    """Every question: Jev questions (all 225, with how many posts answered them) and the 15 text checks."""
    n = d["labeled"]["posts"]
    jev = pd.DataFrame({"id": q["id"], "type": "Jev", "source": q["source"].map(SOURCES).fillna(q["source"]),
                        "question": q["question"], "definition": q["definition"],
                        "yes example": q["yes_example"], "no example": q["no_example"],
                        "posts answered": q["posts_answered"], "share yes": q["share_yes"]})
    text = pd.DataFrame([{"id": c, "type": "Text check", "source": "Rule on the text", "question": TEXT_CHECKS.get(c, c),
                          "definition": "Counted from the text, no Jev", "yes example": "", "no example": "",
                          "posts answered": n, "share yes": d["text_check_share"].get(c)}
                         for c in d["text_check_share"]])
    t = pd.concat([jev, text], ignore_index=True)
    t["used in scorecards"] = t["posts answered"] == n
    return t


def wording(q: pd.DataFrame | None) -> dict[str, str]:
    out = dict(TEXT_CHECKS)
    if q is not None:
        out.update(q.set_index("id")["question"].to_dict())
    return out


def question_wording() -> dict[str, str]:
    """Question id -> the exact question (Jev) or rule (text check)."""
    return wording(load()[1])


# ------------------------------------------------------------------ Pipeline

def pipeline_tab() -> None:
    d, q = load()
    if d is None:
        st.info("Build the data first: uv run python research/multilabel.py dashboard")
        return
    raw, lab, qs = d["raw"], d["labeled"], d["questions"]

    st.subheader("Raw dataset")
    bands = ", ".join(f"{b}: {n:,}" for b, n in sorted(raw["bands"].items()))
    st.markdown(
        f"**{raw['posts']:,} posts** by **{raw['authors']:,} authors**, posted {raw['first']} to {raw['last']} "
        f"(public LinkedIn posts, authors with 1k–20k followers; by follower band, {bands}). "
        f"Authors with 5 or more posts are kept: **{lab['posts']:,} posts by {lab['authors']:,} authors**. "
        f"Split by author: **{lab['train_authors']} train authors** ({lab['train_posts']:,} posts) and "
        f"**{lab['test_authors']} held-out authors** ({lab['test_posts']:,} posts), never used to fit or choose anything.")
    c = raw["counts"]
    st.markdown("**Raw labels** (the only engagement counts in the data, one snapshot per post)")
    st.dataframe(pd.DataFrame([{"raw label": k, "median": v["median"], "mean": v["mean"], "zero on": v["zero"], "max": v["max"]}
                               for k, v in c.items()]),
                 hide_index=True, use_container_width=True, column_config={
                     "median": st.column_config.NumberColumn(format="%.0f"),
                     "mean": st.column_config.NumberColumn(format="%.1f"),
                     "zero on": st.column_config.NumberColumn("zero on (share of posts)", format="percent"),
                     "max": st.column_config.NumberColumn(format="%d")})
    st.caption("Reactions are the total of all six reaction types (like, celebrate, support, love, insightful, funny); "
               "the data has no split by type, no impressions and no comment text.")

    st.markdown("**Labels built from them** (each compares a post with the same author's posts)")
    rows = []
    for k, v in d["labels"].items():
        s = v["stats"]
        typical = (f"{s['rate']:.0%} of posts" if v["binary"]
                   else f"median {np.exp(s['median']):.2f}×, middle 80% {np.exp(s['p10']):.2f}× – {np.exp(s['p90']):.2f}×")
        rows.append({"label": v["name"], "definition": v["definition"], "typical value": typical})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("For the count labels, 1.00× is the author's usual post. For the two 'per reaction' labels the typical value "
               "is the ratio itself: a median of 0.25× is about 1 comment per 4 reactions (with the +1 and +2 smoothing).")

    st.subheader("Questions")
    answers = lab["posts"] * qs["used"]
    st.markdown(
        f"**{qs['used']} questions**: {qs['jev_all_posts']} answered by Jev (P(yes) from 0 to 1) and {qs['text_checks']} text "
        f"checks counted from the text. Every post has every answer: **{lab['posts']:,} posts × {qs['used']} questions = "
        f"{answers:,} answers**.")
    if q is None:
        st.info("The question list needs data/processed/jev/jev_questions.csv: uv run python scripts/combine_jev.py")
        return
    t = question_table(d, q)
    t = t[t["used in scorecards"]].drop(columns=["used in scorecards", "posts answered"])
    with st.expander(f"All {len(t)} questions"):
        st.dataframe(t, hide_index=True, use_container_width=True, height=520,
                     column_config={"share yes": st.column_config.NumberColumn("share yes (P ≥ 0.5)", format="percent")})
        st.caption("Share yes: share of posts where Jev's P(yes) is at least 0.5 (for text checks, where the rule is true).")


# ------------------------------------------------------------------ Scorecard

def effect_text(w: float, binary: bool) -> str:
    return f"{100 * w:+.1f} points" if binary else f"{np.exp(w):.2f}×"


def scorecard_tab() -> None:
    d, q = load()
    if d is None:
        st.info("Build the data first: uv run python research/multilabel.py dashboard")
        return
    labels, words = d["labels"], wording(q)
    st.subheader("One scorecard per label")
    st.markdown(
        f"For each label, the best set of at most 20 questions was searched on {d['labeled']['train_authors']} train authors, "
        f"choosing from all {d['questions']['used']} questions: add the question that raises cross-validated accuracy most, "
        "then swap questions while it improves; the number of questions is also chosen by cross-validation. Each set gets one "
        "weight per question plus post length, fitted within author with the direction fixed by the train data. Held-out accuracy is measured once, on {d['labeled']['test_authors']} "
        "authors never used to fit or choose anything. The TF-IDF baseline reads the post's words directly (single words and "
        "word pairs, ridge regression), fitted and tested the same way.")
    rows = []
    for k, v in labels.items():
        b, tf = v["sizes"][v["best_size"]], v["tfidf"]
        rows.append({"label": v["name"], "questions": b["questions"], "CV accuracy": 100 * b["cv"],
                     "held-out accuracy": 100 * b["test"], "95% range": f"{100 * b['test_ci95'][0]:.1f} – {100 * b['test_ci95'][1]:.1f}",
                     "TF-IDF CV": 100 * tf["cv"], "TF-IDF held-out": 100 * tf["test"],
                     "scorecard − TF-IDF": f"{100 * b['vs_tfidf']['mean']:+.1f} ({100 * b['vs_tfidf']['ci95'][0]:+.1f} to "
                                           f"{100 * b['vs_tfidf']['ci95'][1]:+.1f})"})
    pct = st.column_config.NumberColumn(format="%.1f%%")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, column_config={
        "CV accuracy": pct, "held-out accuracy": pct, "TF-IDF CV": pct, "TF-IDF held-out": pct,
        "95% range": "held-out 95% range",
        "questions": st.column_config.NumberColumn("questions", help="questions with a non-zero weight, plus post length")})
    st.caption("Accuracy: for two posts by the same author whose label differs, how often the higher-scoring one is higher on "
               "that label (50% = coin flip). CV: 5-fold cross-validation over train authors. Scorecard − TF-IDF: paired "
               "difference on held-out authors (points), with its 95% range.")

    st.markdown("#### Details")
    keys = list(labels)
    pick = st.selectbox("Label", keys, format_func=lambda k: labels[k]["name"])
    v = labels[pick]
    s = v["sizes"][v["best_size"]]
    st.markdown(f"**{v['name']}**: {v['definition']}. **{s['questions']} questions** plus post length; held-out accuracy "
                f"{s['test']:.1%} (CV {s['cv']:.1%}).")
    rows = [{"question": words.get(i["id"], i["question"]) + (" (text check)" if i["id"].startswith("text.") else ""),
             "weight": i["weight"], "effect": effect_text(i["weight"], v["binary"]),
             "share of posts": i["train_share"]} for i in s["items"]]
    lw = s["length_per_doubling"]
    rows.append({"question": "Post length, not a question (per doubling of words, up to 120)", "weight": lw,
                 "effect": effect_text(lw, v["binary"]), "share of posts": None})
    w = pd.DataFrame(rows).sort_values("weight", ascending=False)
    st.dataframe(w.style.format({"weight": "{:+.3f}", "share of posts": lambda x: "" if pd.isna(x) else f"{x:.0%}"})
                 .map(lambda x: f"color: {'#2e7d32' if x > 0 else '#c62828'}", subset=["weight"]),
                 hide_index=True, use_container_width=True, height=min(38 + 35 * len(w), 760))
    st.caption(("Effect: change in the chance of a hit, from a clear no to a clear yes, for the same author."
                if v["binary"] else
                "Effect: the label multiplied by this from a clear no to a clear yes, for the same author (exp of the weight).")
               + " Share of posts: train posts where the answer is yes (P ≥ 0.5).")
