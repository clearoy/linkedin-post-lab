"""LinkedIn post dashboard: evaluate a draft on six labels, one scorecard per label with its accuracy, and the pipeline.

Run:
    uv run streamlit run app/dashboard.py

Needs OPENROUTER_API_KEY in .env and data/derived/label_scorecards.json (scripts/run_labels.py bundle).
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # see README "Imports on this Mac"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import theme  # noqa: E402
from labels_view import pipeline_tab, question_wording, scorecard_tab, short_names  # noqa: E402
from linkedin_analysis import judge, labelcards  # noqa: E402
from linkedin_analysis.llm import DecisionsClient, LLMSettings  # noqa: E402

MAX_COST_PER_SESSION = 0.25  # USD, Jev spend cap for one browser session

st.set_page_config(page_title="LinkedIn Post Lab", page_icon="📝", layout="wide")


@st.cache_resource
def jev() -> DecisionsClient:
    return DecisionsClient(LLMSettings.from_env("openrouter"), max_cost_usd=MAX_COST_PER_SESSION, max_connections=8)


# Tab 1: evaluate a post on every label


@st.cache_resource
def _cards(mtime: float) -> dict:
    return labelcards.load()


def cards() -> dict:
    """The six label scorecards (scripts/run_labels.py bundle); reloaded when the file is rewritten."""
    return _cards(labelcards.BUNDLE.stat().st_mtime)


def usd(x: float) -> str:
    """Dollars with enough decimals that a tiny cost does not show as $0.0000."""
    return "$0" if x == 0 else f"${x:.4f}" if x >= 0.001 else f"${x:.5f}"


def ask_jev(texts: list[str], features: list[dict]) -> list[dict[str, float]] | None:
    client = jev()
    posts = [{"urn": f"draft{i}", "media": "text", "body": t} for i, t in enumerate(texts)]  # Jev sees only the text
    with st.spinner(f"Asking Jev {len(features)} questions per draft…"):
        try:
            rows, skipped = judge.judge(client.decide, posts, features, workers=8)
        except Exception as e:  # network or API errors
            st.error(f"Jev call failed: {e}")
            return None
    if skipped:
        st.error(f"Session spending cap (${MAX_COST_PER_SESSION:.2f}) reached. Restart the app to reset it.")
        return None
    st.session_state["spent"] = client.usage.cost_usd
    return [{r["feature_id"]: r["p_yes"] for r in rows if r["urn"] == p["urn"]} for p in posts]


def answers_for(texts: list[str], feats: list[dict]) -> list[dict[str, float]] | None:
    """Jev's answers for each text, asking only for questions not already answered in this session."""
    cache = st.session_state.setdefault("answers", {})
    todo = [t for t in dict.fromkeys(texts) if any(f["id"] not in cache.get(t, {}) for f in feats)]
    if todo:
        missing = [f for f in feats if any(f["id"] not in cache.get(t, {}) for t in todo)]
        new = ask_jev(todo, missing)
        if new is None:
            return None
        for t, a in zip(todo, new):
            cache[t] = {**cache.get(t, {}), **a}
    return [cache[t] for t in texts]


SHORT = {"reactions": "Reactions", "comments": "Comments", "reposts": "Reposts",
         "comment_share": "Comments per reaction", "repost_share": "Reposts per reaction", "hit": "Hit chance"}


def value_text(card: dict, v: float) -> str:
    if card["kind"] == "binary":
        return f"{v:.0%}"
    return f"{v:.2f}× usual" + (" mix" if card["kind"] == "ratio" else "")


def short_value(card: dict, v: float) -> str:
    return f"{v:.0%}" if card["kind"] == "binary" else f"{v:.2f}×"


def unit_text(card: dict) -> str:
    return {"count": "vs usual · ", "ratio": "vs usual mix · ", "binary": "chance · "}[card["kind"]]


def label_help(card: dict) -> str:
    if card["kind"] == "binary":
        what = (f"Chance the post gets at least 2× the author's usual reactions (typical post: "
                f"{card['calibration']['base_rate']:.0%}).")
    elif card["kind"] == "ratio":
        what = "Compared with the author's usual ratio: above 1× means relatively more of it for each reaction."
    else:
        what = (f"Expected compared with the author's usual post (a typical post: {math.exp(card['calibration']['a']):.2f}×, "
                "because usual is a median and the smoothing lifts small counts).")
    return (f"{what} Uses {card['questions']} questions plus length; held-out accuracy {card['test_accuracy']:.1%} "
            "(for two posts by the same author, how often the higher score was higher; 50% = coin flip).")


def percentile_text(p: int) -> str:
    """Where the score sits among train posts."""
    return "Top 1% of posts" if p >= 99 else "Bottom 1% of posts" if p <= 1 else f"Higher than {p}% of posts"


def answer_text(qid: str, values: dict) -> str:
    if qid == "length":
        return f"{int(values['words'])} words"
    if qid not in values:
        return "–"
    v = values[qid]
    return ("yes" if v >= 0.5 else "no") if qid.startswith("text.") else f"{'yes' if v >= 0.5 else 'no'} ({v:.2f})"


def question_rows(b: dict, words: dict) -> list[tuple[str, str]]:
    """(id, shown name) for every question in any label's scorecard, plus length."""
    rows = [(q, words.get(q, q) + (" (text check)" if q.startswith("text.") else "")) for q in b["union"]]
    return rows + [("length", "Post length (per doubling of words, up to 120)")]


def fmt_c(v: float) -> str:
    return "" if pd.isna(v) else "0.00" if abs(v) < 0.005 else f"{v:+.2f}"


def color_c(v: str) -> str:
    return f"color: {theme.GREEN}" if v.startswith("+") else f"color: {theme.RED}" if v.startswith("-") else ""


def contribution_rows(r: dict, values: dict, words: dict, lab: str) -> tuple[list[dict], list[dict]]:
    """(helps, hurts) checklist rows for one label: each question's contribution to its score, strongest first."""
    c = {q: v for q, v in r[lab]["contributions"].items() if abs(v) >= 0.005}
    top = max((abs(v) for v in c.values()), default=1.0)
    short = short_names()
    make = lambda q, v, color: {"q": short.get(q, q), "sub": f"Answer: {answer_text(q, values)}",  # noqa: E731
                                "v": f"{v:+.2f}", "fill": abs(v) / top, "color": color,
                                "title": words.get(q, "Number of words" if q == "length" else q)}
    helps = [make(q, v, theme.GREEN) for q, v in sorted(c.items(), key=lambda t: -t[1]) if v > 0]
    hurts = [make(q, v, theme.RED) for q, v in sorted(c.items(), key=lambda t: t[1]) if v < 0]
    return helps, hurts


def contributions_table(b: dict, labels: dict, values: list[dict], results: list[dict], words: dict) -> None:
    """Every question x every label (one draft), or the A - B difference (two drafts)."""
    if len(results) == 1:
        r = results[0]
        t = pd.DataFrame([{"Question": name, "Answer": answer_text(q, values[0]),
                           **{SHORT[lab]: r[lab]["contributions"].get(q, float("nan")) for lab in labels}}
                          for q, name in question_rows(b, words)])
    else:
        a, c = results
        t = pd.DataFrame([{"Question": name, "Answer A": answer_text(q, values[0]), "Answer B": answer_text(q, values[1]),
                           **{SHORT[lab]: a[lab]["contributions"].get(q, float("nan"))
                              - c[lab]["contributions"].get(q, float("nan")) for lab in labels}}
                          for q, name in question_rows(b, words)])
    num = [SHORT[lab] for lab in labels]
    t = t.assign(_k=t[num].abs().sum(axis=1)).sort_values("_k", ascending=False).drop(columns="_k")
    t[num] = t[num].map(fmt_c)  # text, so a label that does not use the question shows blank
    st.dataframe(t.style.map(color_c, subset=num),
                 hide_index=True, use_container_width=True, height=min(38 + 35 * len(t), 640))
    st.caption("Each label column is that question's contribution to the label's score: weight × (answer − the average "
               "post's answer). Blank: the label's scorecard does not use the question. Contributions add up to the score; "
               "+0.10 on a count label is about 10% more for the same author.")


def evaluate_tab() -> None:
    b = cards()
    labels = b["labels"]
    n_jev, n_text = len(b["features"]), len(b["union"]) - len(b["features"])
    with st.container(border=True, key="card_ev1"):
        compare = st.toggle("Compare two drafts")
        n = 2 if compare else 1
        cols = st.columns(n)
        texts = [cols[i].text_area(f"Draft {'AB'[i]}" if compare else "Your post", height=200, key=f"draft{i}",
                                   placeholder="Paste a LinkedIn post draft…") for i in range(n)]
        go = st.button("Evaluate", type="primary", disabled=not all(t.strip() for t in texts))
        st.caption(f"Scores the text on six labels at once. Jev answers {n_jev} questions; {n_text} text checks and the "
                   f"length are counted from the text · about {usd(n_jev * judge.USD_PER_QUESTION)} per draft · "
                   f"spent this session {usd(st.session_state.get('spent', 0))}.")
    if go:
        if answers_for(texts, b["features"]) is None:
            return
        st.session_state["eval"] = texts
        st.rerun()  # refresh the spend line above
    ev = st.session_state.get("eval")
    if not ev or len(ev) != n:
        return
    if ev != texts:
        st.warning("The text changed since the last evaluation. Click **Evaluate** to score the new version.")
    cache = st.session_state.get("answers", {})
    values = [labelcards.post_values(b, cache.get(t, {}), t) for t in ev]
    results = [labelcards.score_all(b, v) for v in values]
    words = question_wording()

    if not compare:
        r = results[0]
        hit, base = r["hit"]["value"], labels["hit"]["calibration"]["base_rate"]
        with st.container(border=True, key="card_ev2"):
            theme.show(theme.hero(f"{hit:.0%}", "chance of a hit (2× this author's usual reactions)", kicker="Your post"),
                       theme.chips(percentile_text(r["hit"]["percentile"]),
                                   f"{hit / base:.1f}× a typical post" if base else ""),
                       theme.dots("A typical post", base, f"{base:.0%}"),
                       theme.dots("Your post", hit, f"{hit:.0%}"))
        with st.container(border=True, key="card_ev3"):
            theme.show(theme.section("Every label", right="vs the author's usual post"), theme.rows([
                {"q": SHORT[lab], "sub": unit_text(card) + percentile_text(r[lab]["percentile"]),
                 "v": short_value(card, r[lab]["value"]),
                 "fill": r[lab]["percentile"] / 100, "color": theme.GREEN if r[lab]["percentile"] >= 50 else theme.RED}
                for lab, card in labels.items()]))
            theme.show(theme.note("Bar: where the post ranks among past posts on that label (green: better than half)."))
        with st.container(border=True, key="card_ev4"):
            lab = st.segmented_control("What drives", list(labels), default="reactions",
                                       format_func=lambda k: SHORT[k], key="drives") or "reactions"
            helps, hurts = contribution_rows(r, values[0], words, lab)
            card = labels[lab]
            theme.show(theme.note(label_help(card)))
            theme.show(theme.section("Helps", len(helps), "Strongest first"), theme.rows(helps) if helps else
                       theme.note("Nothing in this post raises this label."))
            theme.show(theme.divider(), theme.section("Hurts", len(hurts)), theme.rows(hurts) if hurts else
                       theme.note("Nothing in this post lowers this label."))
    else:
        a, c = results
        with st.container(border=True, key="card_ev5"):
            theme.show(theme.section("Draft A vs Draft B", right="higher score wins"), theme.rows([
                {"q": SHORT[lab], "sub": f"A {value_text(card, a[lab]['value'])} · B {value_text(card, c[lab]['value'])}",
                 "v": "A" if a[lab]["score"] > c[lab]["score"] + 1e-9 else "B" if c[lab]["score"] > a[lab]["score"] + 1e-9
                 else "same",
                 "fill": min(1.0, abs(a[lab]["score"] - c[lab]["score"]) / 0.7),
                 "color": theme.BLUE} for lab, card in labels.items()]))
            theme.show(theme.note("Bar: how far apart the two drafts score on that label (full bar = about 2× for the "
                                  "same author)."))
    with st.expander("Every question for every label"):
        contributions_table(b, labels, values, results, words)


theme.inject()
theme.show(theme.header("Post Lab", theme.chips("LinkedIn · six labels")))
tab1, tab2, tab3 = st.tabs(["Evaluate a post", "Scorecard", "Pipeline"])
with tab1:
    if labelcards.BUNDLE.exists():
        evaluate_tab()
    else:
        st.info("Build the scorecards first: uv run python scripts/run_labels.py bundle")
with tab2:
    scorecard_tab()
with tab3:
    pipeline_tab()
