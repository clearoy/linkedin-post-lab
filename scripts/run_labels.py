"""Run the six-label pipeline (src/linkedin_analysis/pipeline.py). No Jev calls.

Usage:
    uv run python scripts/run_labels.py effects            # each question alone, per label   -> results/effects.csv
    uv run python scripts/run_labels.py search LABEL ...   # best <= 20 questions per label    -> results/search_<label>.json
    uv run python scripts/run_labels.py search all         # every label, one after another (a search takes 15-30 min)
    uv run python scripts/run_labels.py tfidf              # TF-IDF baseline per label         -> results/tfidf.json
    uv run python scripts/run_labels.py keywords           # TF-IDF on 10-50 keywords (~30 min) -> results/tfidf_keywords.json
    uv run python scripts/run_labels.py dashboard          # what the dashboard tabs show      -> results/dashboard.json
    uv run python scripts/run_labels.py bundle             # scoring a draft                   -> data/derived/label_scorecards.json

Order: effects, search, tfidf, keywords, dashboard, bundle. Needs data/raw, data/jev and data/derived/{labels,splits}.parquet
(scripts/build_labels.py, scripts/build_splits.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # see README "Imports on this Mac"

from linkedin_analysis import pipeline  # noqa: E402
from linkedin_analysis.paths import RESULTS  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd, args = sys.argv[1], sys.argv[2:]
    RESULTS.mkdir(exist_ok=True)
    if cmd == "effects":
        df, pool = pipeline.prepare()
        print(f"{len(df):,} posts, {len(pool)} questions, {len(pipeline.LABELS)} labels", flush=True)
        res = pipeline.effects(df, pool)
        res.round(5).to_csv(RESULTS / "effects.csv", index=False)
        print(res.groupby("label")[["passed", "confirmed"]].sum().astype(int).to_string())
    elif cmd == "search":
        for lab in (list(pipeline.LABELS) if args == ["all"] else args):
            pipeline.search(lab)
    elif cmd == "tfidf":
        pipeline.tfidf()
    elif cmd == "keywords":
        pipeline.tfidf_keywords()
    elif cmd == "dashboard":
        pipeline.dashboard_data()
    elif cmd == "bundle":
        pipeline.bundle()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
