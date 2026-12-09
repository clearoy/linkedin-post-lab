"""Dashboard tabs: Pipeline (the dataset, labels and every question) and Scorecard (one scorecard per label vs TF-IDF).

Reads results/dashboard.json (scripts/run_labels.py dashboard) and data/jev/jev_questions.csv.
"""

import json

import numpy as np
import pandas as pd
import streamlit as st

import theme

from linkedin_analysis.paths import JEV_QUESTIONS as QUESTIONS
from linkedin_analysis.paths import RESULTS

DATA = RESULTS / "dashboard.json"
KEYWORDS = RESULTS / "tfidf_keywords.json"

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


@st.cache_data
def _keywords(mtime: float) -> dict | None:
    return json.loads(KEYWORDS.read_text()) if KEYWORDS.exists() else None


def keywords() -> dict | None:
    """TF-IDF on 10-50 keywords per label (scripts/run_labels.py keywords)."""
    return _keywords(KEYWORDS.stat().st_mtime if KEYWORDS.exists() else 0.0)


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


TEXT_SHORT = {
    "text.under_80_words": "Under 80 words", "text.over_250_words": "Over 250 words", "text.has_link": "Has a link",
    "text.has_hashtag": "Has a hashtag", "text.three_plus_hashtags": "Three or more hashtags",
    "text.has_emoji": "Has an emoji", "text.three_plus_emoji": "Three or more emoji",
    "text.has_bullet_or_numbered_list": "Bullet or numbered lines", "text.first_line_under_60_chars": "Short first line",
    "text.first_line_is_question": "Opens with a question", "text.first_line_has_number": "First line has a number",
    "text.ends_with_question": "Ends with a question", "text.has_exclamation": "Has an exclamation mark",
    "text.short_paragraphs": "Short paragraphs", "text.single_block": "One block of text",
}


@st.cache_data
def _short(mtime: float) -> dict[str, str]:
    names = pd.read_csv(QUESTIONS).set_index("id")["name"].to_dict() if QUESTIONS.exists() else {}
    out = {i: n.replace("_", " ").strip().capitalize() for i, n in names.items()}
    return out | TEXT_SHORT | {"length": "Post length"}


def short_names() -> dict[str, str]:
    """Question id -> a short readable name (from the question's id), for compact lists."""
    return _short(QUESTIONS.stat().st_mtime if QUESTIONS.exists() else 0.0)


def question_wording() -> dict[str, str]:
    """Question id -> the exact question (Jev) or rule (text check)."""
    return wording(load()[1])


# ------------------------------------------------------------------ Pipeline

def pipeline_tab() -> None:
    d, q = load()
    if d is None:
        st.info("Build the data first: uv run python scripts/run_labels.py dashboard")
        return
    raw, lab, qs = d["raw"], d["labeled"], d["questions"]
    answers = lab["posts"] * qs["used"]
    theme.show(theme.stats([
        (f"{raw['posts']:,}", f"posts scraped, {raw['first']} to {raw['last']}"),
        (f"{raw['authors']:,}", "authors, 1k–20k followers"),
        (f"{lab['posts']:,}", f"posts used ({lab['authors']} authors with 5+ posts)"),
        (f"{lab['train_authors']} / {lab['test_authors']}", "train / held-out authors"),
        (f"{qs['used']}", f"questions ({qs['jev_all_posts']} Jev + {qs['text_checks']} text checks)"),
        (f"{answers:,}", "answers, every post × every question"),
    ]))

    with st.container(border=True, key="card_lv1"):
        theme.show(theme.section("Raw labels", right="one snapshot per post"), theme.rows([
            {"q": k.capitalize(), "sub": f"median {v['median']:,.0f} · mean {v['mean']:,.1f} · max {v['max']:,}",
             "v": f"{v['zero']:.0%} zero", "fill": v["zero"], "color": theme.MUTED} for k, v in raw["counts"].items()]),
            theme.note("Bar: share of posts with none. Reactions are the total of all six reaction types (like, "
                       "celebrate, support, love, insightful, funny); the data has no split by type, no impressions "
                       "and no comment text."))

    with st.container(border=True, key="card_lv2"):
        items = []
        for v in d["labels"].values():
            st_ = v["stats"]
            typical = (f"{st_['rate']:.0%} of posts" if v["binary"] else f"median {np.exp(st_['median']):.2f}×")
            items.append({"q": v["name"], "sub": v["definition"], "v": typical, "fill": None})
        theme.show(theme.section("Labels built from them", right="each vs the same author's posts"),
                   theme.rows(items),
                   theme.note("For the count labels, 1.00× is the author's usual post. For the two 'per reaction' "
                              "labels the value is the ratio itself: a median of 0.25× is about 1 comment per 4 "
                              "reactions (with the +1 and +2 smoothing)."))

    with st.container(border=True, key="card_lv3"):
        theme.show(theme.section("Questions", qs["used"]),
                   theme.note(f"{qs['jev_all_posts']} questions answered by Jev for every post (P(yes) from 0 to 1) and "
                              f"{qs['text_checks']} text checks counted from the text."))
        if q is None:
            st.info("The question list needs data/jev/jev_questions.csv.")
            return
        t = question_table(d, q)
        t = t[t["used in scorecards"]][["question", "type", "share yes", "definition", "yes example", "no example",
                                        "source", "id"]]
        if st.toggle(f"Show all {len(t)} questions", key="show_questions"):
            st.dataframe(t, hide_index=True, use_container_width=True, height=520,
                         column_config={"share yes": st.column_config.NumberColumn("share yes (P ≥ 0.5)", format="percent")})
            st.caption("Share yes: share of posts where Jev's P(yes) is at least 0.5 (for text checks, where the rule "
                       "is true).")


# ------------------------------------------------------------------ Scorecard

def effect_text(w: float, binary: bool) -> str:
    return f"{100 * w:+.1f} pts" if binary else f"{np.exp(w):.2f}×"


def pts(x: float) -> str:
    return f"{100 * x:.1f}%"


def scorecard_tab() -> None:
    d, q = load()
    if d is None:
        st.info("Build the data first: uv run python scripts/run_labels.py dashboard")
        return
    labels, words = d["labels"], wording(q)
    with st.container(border=True, key="card_lv4"):
        theme.show(theme.section("Held-out accuracy by label", right="50% = coin flip"), theme.rows([
            {"q": v["name"],
             "sub": f"{b['questions']} questions · CV {pts(b['cv'])} · TF-IDF {pts(v['tfidf']['test'])}",
             "v": pts(b["test"]), "fill": (b["test"] - 0.5) / 0.25, "color": theme.BLUE}
            for v in labels.values() for b in [v["sizes"][v["best_size"]]]]))
        theme.show(theme.note(
            f"Accuracy: for two posts by the same author whose label differs, how often the higher-scoring one is higher "
            f"on that label. Each label's best set of at most 20 questions was searched on {d['labeled']['train_authors']} "
            f"train authors from all {d['questions']['used']} questions, with the number of questions chosen by "
            f"cross-validation (CV); held-out accuracy is measured once, on {d['labeled']['test_authors']} authors never "
            "used to fit or choose anything. TF-IDF reads the post's words directly (ridge regression), fitted and tested "
            "the same way. Bar: 50% to 75%."))
        if st.toggle("Show the full table with 95% ranges", key="show_full_table"):
            rows = []
            for v in labels.values():
                b, tf = v["sizes"][v["best_size"]], v["tfidf"]
                rows.append({"label": v["name"], "questions": b["questions"], "CV accuracy": 100 * b["cv"],
                             "held-out accuracy": 100 * b["test"],
                             "95% range": f"{100 * b['test_ci95'][0]:.1f} – {100 * b['test_ci95'][1]:.1f}",
                             "TF-IDF CV": 100 * tf["cv"], "TF-IDF held-out": 100 * tf["test"],
                             "scorecard − TF-IDF": f"{100 * b['vs_tfidf']['mean']:+.1f} "
                                                   f"({100 * b['vs_tfidf']['ci95'][0]:+.1f} to "
                                                   f"{100 * b['vs_tfidf']['ci95'][1]:+.1f})"})
            pct = st.column_config.NumberColumn(format="%.1f%%")
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, column_config={
                "CV accuracy": pct, "held-out accuracy": pct, "TF-IDF CV": pct, "TF-IDF held-out": pct,
                "95% range": "held-out 95% range"})
            st.caption("Scorecard − TF-IDF: paired difference on held-out authors (points), with its 95% range.")

    kw = keywords()
    if kw:
        with st.container(border=True, key="card_lv6"):
            theme.show(theme.section("Questions vs keywords", right="held-out accuracy"), theme.table(
                ["Label", "Your scorecard", "Full TF-IDF", "Frequent 10 · 20 · 50", "Predictive 10 · 20 · 50"],
                [[v["name"], f"{pts(v['sizes'][v['best_size']]['test'])} ({v['sizes'][v['best_size']]['questions']} q)",
                  pts(v["tfidf"]["test"]),
                  " · ".join(f"{100 * kw[k][f'frequent_{n}']['test']:.1f}" for n in (10, 20, 50)),
                  " · ".join(f"{100 * kw[k][f'selected_{n}']['test']:.1f}" for n in (10, 20, 50))]
                 for k, v in labels.items() if k in kw], best_col=1),
                theme.note("TF-IDF limited to 10, 20 or 50 keywords, everything else as the full TF-IDF (word pairs, "
                           "ridge, author-fold CV, one held-out score). Frequent: the most common terms. Predictive: "
                           "the terms with the largest weights in the full TF-IDF, chosen on train authors only. Fewer "
                           "keywords lose 1–9 points against the full TF-IDF, and your 7–18 questions beat every "
                           "50-keyword version by 3–6 points."))

    with st.container(border=True, key="card_lv5"):
        pick = st.segmented_control("Label", list(labels), default="reactions",
                                    format_func=lambda k: labels[k]["name"], key="sc_label") or "reactions"
        v = labels[pick]
        s = v["sizes"][v["best_size"]]
        diff = s["vs_tfidf"]
        theme.show(theme.hero(pts(s["test"]), "held-out accuracy", kicker=v["name"]),
                   theme.chips(f"{s['questions']} questions + length", f"CV {pts(s['cv'])}",
                               f"TF-IDF {pts(v['tfidf']['test'])}",
                               f"{100 * diff['mean']:+.1f} pts vs TF-IDF ({100 * diff['ci95'][0]:+.1f} to "
                               f"{100 * diff['ci95'][1]:+.1f})"),
                   theme.note(f"{v['definition']}."))
        short = short_names()
        items = [(short.get(i["id"], i["question"]), i["weight"],
                  f"{i['train_share']:.0%} of posts" + (" · text check" if i["id"].startswith("text.") else ""),
                  words.get(i["id"], i["question"])) for i in s["items"]]
        items.append(("Post length", s["length_per_doubling"], "per doubling of words, up to 120", "Number of words"))
        top = max(abs(i[1]) for i in items)
        make = lambda name, w, share, full, color: {"q": name, "sub": share, "v": effect_text(w, v["binary"]),  # noqa: E731
                                                    "fill": abs(w) / top, "color": color, "title": full}
        helps = [make(*i, theme.GREEN) for i in sorted(items, key=lambda t: -t[1]) if i[1] > 0]
        hurts = [make(*i, theme.RED) for i in sorted(items, key=lambda t: t[1]) if i[1] < 0]
        theme.show(theme.divider(), theme.section("Helps", len(helps), "Strongest first"), theme.rows(helps))
        if hurts:
            theme.show(theme.divider(), theme.section("Hurts", len(hurts)), theme.rows(hurts))
        theme.show(theme.note(("Effect: change in the chance of a hit from a clear no to a clear yes, for the same author."
                               if v["binary"] else
                               "Effect: the label multiplied by this from a clear no to a clear yes, for the same author.")
                              + " Share: train posts where the answer is yes."))
        if kw and pick in kw:
            words20 = kw[pick]["selected_20"]["keywords"]
            theme.show(theme.divider(), theme.section("Keywords", 20, "TF-IDF, 20 most predictive"),
                       theme.colored_chips([(w, "up" if c > 0 else "down") for w, c in words20]),
                       theme.note("Green: words that go with a higher value for the same author; red: lower. Names "
                                  "and one-off words show the keyword model memorising particular authors, which is "
                                  "why it does worse on held-out authors."))
