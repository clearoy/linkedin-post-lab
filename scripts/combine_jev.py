"""Combine every Jev answer into one wide table, plus one table describing the questions.

Usage:
    uv run python scripts/combine_jev.py

Reads the 8 judgment folders (first question bank on train and test posts, and the screen /
confirm / generate stages of research rounds 1 and 2) and the three question banks. No Jev calls.
The original folders are left as they are; the research scripts still read those.

Writes (data/ is gitignored: internal data, never commit):
    data/processed/jev/jev_answers.parquet  one row per post: urn, author, split, then one column per
                                            question with Jev's P(yes); empty where it was not asked
    data/processed/jev/jev_questions.csv    one row per question: source, wording, definition,
                                            examples, posts answered, share answered yes (P >= 0.5)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # see README "Imports on this Mac"

import pandas as pd  # noqa: E402

from linkedin_analysis.paths import PROCESSED  # noqa: E402

R = PROCESSED / "research"
FOLDERS = [PROCESSED / "judgments_full_train", PROCESSED / "judgments_full_test"] + [
    R / f"judgments_{r}_{stage}" for r in ("r1", "r2") for stage in ("screen", "confirm", "generate")]
BANKS = {"first bank": PROCESSED / "features" / "feature_bank_general.json",
         "research round 1": R / "bank_round1.json", "research round 2": R / "bank_round2.json"}
OUT = PROCESSED / "jev"


def main() -> None:
    # answers: folders never overlap (same post and question), which is checked rather than assumed
    wide, n_long = None, 0
    for d in FOLDERS:
        w = pd.read_parquet(d / "features.parquet").set_index("urn")
        assert w.index.is_unique, d
        n_long += int(w.notna().sum().sum())
        if wide is not None:
            both = wide.reindex(index=w.index, columns=w.columns).notna() & w.notna()
            assert not both.to_numpy().any(), f"{d.name} repeats answers already loaded"
        wide = w if wide is None else wide.combine_first(w)
    assert int(wide.notna().sum().sum()) == n_long

    # questions, in bank order; every answered column must have a definition
    rows = []
    for source, path in BANKS.items():
        for f in json.loads(path.read_text())["features"]:
            rows.append({"id": f["id"], "source": source, "name": f["name"], "dimension": f.get("dimension"),
                         "question": f["question"], "definition": f["definition"],
                         "yes_example": f["yes_example"], "no_example": f["no_example"]})
    q = pd.DataFrame(rows).drop_duplicates("id")
    q = q[q["id"].isin(wide.columns)].reset_index(drop=True)
    missing = set(wide.columns) - set(q["id"])
    assert not missing, f"answers without a question definition: {sorted(missing)[:5]}"
    q["posts_answered"] = [int(wide[i].notna().sum()) for i in q["id"]]
    q["share_yes"] = [round(float((wide[i].dropna() >= 0.5).mean()), 4) for i in q["id"]]

    # one row per post, with author and train/test split for joining; columns in question order
    labels = pd.read_parquet(PROCESSED / "labels.parquet")[["urn", "author"]]
    splits = pd.read_parquet(PROCESSED / "splits.parquet")[["author", "split"]]
    keys = labels.merge(splits, on="author", how="left")
    out = keys.merge(wide[q["id"].tolist()].reset_index(), on="urn", how="right")
    out = out.sort_values(["split", "author", "urn"]).reset_index(drop=True)

    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "jev_answers.parquet", index=False)
    q.to_csv(OUT / "jev_questions.csv", index=False)

    full = (q["posts_answered"] == len(out)).sum()
    print(f"{len(out):,} posts x {len(q)} questions; {n_long:,} answers "
          f"({full} questions answered for every post)")
    print(q.groupby("source")["posts_answered"].agg(["count", "min", "max"]).to_string())
    print(f"Wrote {OUT / 'jev_answers.parquet'} and {OUT / 'jev_questions.csv'}")


if __name__ == "__main__":
    main()
