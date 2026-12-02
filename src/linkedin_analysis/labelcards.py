"""Score a post on all six labels with the per-label scorecards (research/multilabel.py bundle).

Each label has its own set of questions (at most 20) with one weight each, plus post length:

    contribution of a question = weight * (answer - average train post's answer)
    score = sum of contributions + length weight * (log(min(words, cap)) - average)

Jev answers the union of all labels' questions once per post; text checks and length are counted locally.

Reading a score (calibrations fitted on train out-of-fold scores, never on held-out authors):
  count labels (reactions, comments, reposts)  exp(a + b * score) = expected x the author's usual
  ratio labels (comments / reposts per reaction) exp(a + b * score) = x the author's usual mix
  hit                                          1 / (1 + exp(-(a + b * score))) = chance of 2x usual reactions
"""

import bisect
import json
import math
from pathlib import Path

import pandas as pd

from .paths import PROCESSED
from .textchecks import text_checks

BUNDLE = PROCESSED / "research" / "label_scorecards.json"


def load(path: Path = BUNDLE) -> dict:
    return json.loads(path.read_text())


def post_values(bundle: dict, p_yes: dict[str, float], text: str) -> dict[str, float]:
    """Every input for one post: Jev answers, text checks and word count. A missing or refused Jev answer is left out,
    so it falls back to the average post's value (adds nothing) in `score_label`."""
    values = {k: float(v) for k, v in p_yes.items() if v is not None and not math.isnan(v)}
    checks = text_checks(pd.Series([text])).iloc[0].to_dict()
    values.update({k: float(v) for k, v in checks.items() if k in bundle["union"]})
    values["words"] = len(text.split())
    return values


def length_value(words: float, cap: int) -> float:
    return math.log(min(max(words, 1), cap))


def score_label(card: dict, values: dict[str, float], cap: int) -> dict:
    """One label: score, its readable value, percentile among train posts, and each question's contribution."""
    contrib = {i["id"]: i["weight"] * (values.get(i["id"], i["mean"]) - i["mean"]) for i in card["items"]}
    ln = card["length"]
    contrib["length"] = ln["weight"] * (length_value(values["words"], cap) - ln["mean"])
    s = sum(contrib.values())
    cal = card["calibration"]
    z = cal["a"] + cal["b"] * s
    value = 1 / (1 + math.exp(-z)) if card["kind"] == "binary" else math.exp(z)
    # quantiles at 0%, 1%, ..., 100%: the number below the score is about the percent of train posts scoring lower
    pct = min(bisect.bisect_left(card["train_score_quantiles"], s), 100)
    return {"score": s, "value": value, "percentile": pct, "contributions": contrib}


def score_all(bundle: dict, values: dict[str, float]) -> dict[str, dict]:
    return {lab: score_label(card, values, bundle["length_cap"]) for lab, card in bundle["labels"].items()}
