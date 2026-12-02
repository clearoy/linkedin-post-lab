import math

from linkedin_analysis import labelcards as lc


def bundle():
    quant = [i / 100 - 0.5 for i in range(101)]  # train scores from -0.5 to 0.5
    return {
        "length_cap": 120,
        "union": ["good", "bad", "text.has_link"],
        "labels": {
            "reactions": {"kind": "count", "items": [{"id": "good", "weight": 0.3, "mean": 0.2},
                                                     {"id": "text.has_link", "weight": -0.1, "mean": 0.3}],
                          "length": {"weight": 0.1, "mean": math.log(100)},
                          "calibration": {"a": 0.05, "b": 0.5}, "train_score_quantiles": quant},
            "comment_share": {"kind": "ratio", "items": [{"id": "bad", "weight": 0.2, "mean": 0.4}],
                              "length": {"weight": 0.0, "mean": math.log(100)},
                              "calibration": {"a": 0.0, "b": 0.5}, "train_score_quantiles": quant},
            "hit": {"kind": "binary", "items": [{"id": "good", "weight": 0.1, "mean": 0.2}],
                    "length": {"weight": 0.0, "mean": math.log(100)},
                    "calibration": {"a": -1.6, "b": 4.0, "base_rate": 0.17}, "train_score_quantiles": quant},
        },
    }


WORDS_100 = " ".join(["w"] * 100)


def test_average_post_scores_zero_on_every_label():
    b = bundle()
    values = lc.post_values(b, {}, WORDS_100)  # no Jev answers -> each falls back to the average
    values["text.has_link"] = 0.3
    r = lc.score_all(b, values)
    for lab, x in r.items():
        assert abs(x["score"]) < 1e-9, lab
    assert math.isclose(r["reactions"]["value"], math.exp(0.05))
    assert math.isclose(r["hit"]["value"], 1 / (1 + math.exp(1.6)))
    assert r["reactions"]["percentile"] == 50


def test_score_is_sum_of_contributions():
    b = bundle()
    values = lc.post_values(b, {"good": 1.0, "bad": 0.0, "unused": 1.0}, WORDS_100 + " https://x.com")
    r = lc.score_all(b, values)
    c = r["reactions"]["contributions"]
    assert math.isclose(c["good"], 0.3 * 0.8)
    assert math.isclose(c["text.has_link"], -0.1 * (1 - 0.3))  # counted from the text
    assert math.isclose(c["length"], 0.1 * (math.log(101) - math.log(100)))
    for x in r.values():
        assert math.isclose(x["score"], sum(x["contributions"].values()))
    assert math.isclose(r["comment_share"]["contributions"]["bad"], 0.2 * -0.4)


def test_length_is_capped_and_percentile_bounded():
    b = bundle()
    long = lc.score_all(b, lc.post_values(b, {"good": 1.0}, " ".join(["w"] * 500)))
    capped = lc.score_all(b, lc.post_values(b, {"good": 1.0}, " ".join(["w"] * 120)))
    assert math.isclose(long["reactions"]["score"], capped["reactions"]["score"])
    assert 0 <= long["reactions"]["percentile"] <= 100
