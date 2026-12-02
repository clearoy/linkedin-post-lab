"""Project paths and dataset constants.

data/ is local only (gitignored, internal data):
  raw/       the scraped posts, one parquet per follower band              (source: GCS_POSTS)
  jev/       jev_answers.parquet (Jev's P(yes) per post and question) and jev_questions.csv (the questions)
  derived/   labels, splits and the dashboard's scorecard bundle, all rebuilt from raw/ and jev/
  llm_cache/ every LLM reply, so asking the same question about the same post again costs nothing
results/ holds statistics only and is committed.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
JEV = DATA / "jev"
DERIVED = DATA / "derived"
CACHE = DATA / "llm_cache"
RESULTS = ROOT / "results"

JEV_ANSWERS = JEV / "jev_answers.parquet"
JEV_QUESTIONS = JEV / "jev_questions.csv"

BANDS = ("1k-10k", "10k-20k")

GCS_POSTS = "gs://prototypes-498523-linkedin-post-model/2026-10-19/posts/"
