# LinkedIn Analysis

Public LinkedIn posts, Jev's answers to 188 yes/no questions about each one, and what those answers say about
reactions, comments and reposts. A dashboard scores a new draft on six labels.

> **Internal Vela research data. Do not share it outside Vela and do not publish it.**
> Everything in `data/` is listed in `.gitignore`, so it stays out of this repo.

## At a glance

| | `posts_1k-10k` | `posts_10k-20k` |
|---|---|---|
| Posts | 9,508 | 6,335 |
| Authors | 676 | 371 |
| Author followers | 1,001 – 9,976 (median 3,258) | 10,006 – 19,999 (median 13,302) |
| Posts per author | 1 – 29 (median 13) | 1 – 30 (median 17) |
| Median reactions | 5 | 10 |
| `hit` = top 5% of the band | 482 posts, 77+ reactions | 318 posts, 148+ reactions |
| `viral` = top 1% of the band | 96 posts, 220+ reactions | 64 posts, 443+ reactions |
| Posted | Jul 19 – Oct 16, 2026 | Jul 19 – Oct 16, 2026 |
| Scraped | Oct 18–19, 2026 | Oct 18–19, 2026 |

**Topics:** startups, AI/LLMs, AI research, venture capital.
**Collection:** Apify (HarvestAPI actors), public posts only, no LinkedIn login.
**Follower bands:** posts are split into two files by the author's follower count, so each post is compared with posts from accounts of a similar size.

## Data

Everything in `data/` is local only (gitignored). The first two folders are the irreplaceable ones.

| Folder | What it holds |
|---|---|
| `data/raw/` | `posts_1k-10k.parquet`, `posts_10k-20k.parquet`: the scraped posts (columns below). Download command under Setup. |
| `data/jev/` | `jev_answers.parquet`: Jev's P(yes) for every post and question (15,331 posts × 225 questions; 173 questions answered for every post, the other 52 for part of the posts only). `jev_questions.csv`: each question's wording, definition, yes and no examples, how many posts answered it and the share of yes. |
| `data/derived/` | Rebuilt from the two above: `labels.parquet` and `splits.parquet` (scripts/build_labels.py, build_splits.py) and `label_scorecards.json`, the dashboard's scoring bundle. |
| `data/llm_cache/` | Every Jev and DeepSeek reply (2.6 GB), so asking the same question about the same post again costs nothing. |

**Labels.** Posts by authors with 5 or more posts (15,331 posts, 832 authors), each compared with the same author's
usual post: reactions, comments and reposts vs usual, comments per reaction, reposts per reaction, and hit (at least
2× usual reactions). Authors are split into 667 train authors (5 cross-validation folds) and 165 held-out authors.

**Results.** [REPORT.md](REPORT.md) has the findings; `results/` holds the statistics behind it (committed).
Jev spend for the research: $4.72 of a $5.00 budget ([results/jev_spend.json](results/jev_spend.json)).

## Project layout

```
linkedin-analysis/
├── README.md, REPORT.md
├── data/                      local only (see Data)
├── src/linkedin_analysis/
│   ├── data.py, paths.py      load the raw posts; every path in one place
│   ├── labels.py, splits.py   author-relative labels; train / held-out split by author
│   ├── textchecks.py          the 15 yes/no checks counted from the text
│   ├── llm.py, judge.py       LLM clients with cache and spending cap; asking Jev yes/no questions
│   ├── discovery.py, prompts/ proposing new questions with DeepSeek
│   ├── stats.py               within-author effects, sign-fixed ridge, pairwise accuracy, author bootstrap
│   ├── pipeline.py            the six-label pipeline (effects, per-label search, TF-IDF, dashboard data)
│   └── labelcards.py          scoring a new post on the six labels
├── scripts/
│   ├── build_labels.py, build_splits.py      data/raw -> data/derived/labels.parquet, splits.parquet
│   ├── run_labels.py                          the six-label pipeline -> results/ and the dashboard bundle
│   └── discover_features.py, judge_features.py   propose new questions, ask Jev about them
├── results/                   statistics behind REPORT.md and the dashboard
├── app/                       Streamlit dashboard: Evaluate a post, Scorecard, Pipeline
└── tests/
```

## Run

```bash
uv run python scripts/build_labels.py      # labels from the raw posts
uv run python scripts/build_splits.py      # train / held-out authors, 5 folds
uv run python scripts/run_labels.py effects
uv run python scripts/run_labels.py search all    # 15-30 minutes a label
uv run python scripts/run_labels.py tfidf
uv run python scripts/run_labels.py keywords   # TF-IDF on 10-50 keywords, about 30 minutes
uv run python scripts/run_labels.py dashboard
uv run python scripts/run_labels.py bundle
uv run streamlit run app/dashboard.py      # http://localhost:8501
uv run pytest
```

None of these call Jev. The dashboard's **Evaluate a post** does: about $0.0003 per draft (49 questions), capped at
$0.25 per session.

**Adding questions.** `scripts/discover_features.py` proposes questions (DeepSeek) into
`data/derived/new_questions/`; `scripts/judge_features.py --bank data/derived/new_questions/feature_bank.json`
asks Jev about them into `data/derived/new_answers/` (check the cost with `--dry-run` first). To use them in the
pipeline, add their columns to `data/jev/jev_answers.parquet` and their rows to `jev_questions.csv` (there is no
script for that merge yet).

## Setup

The project uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Put your API keys in `.env` (gitignored; template in `.env.example`):
`DEEPSEEK_API_KEY` for proposing questions and `OPENROUTER_API_KEY` for Jev.

```bash
gcloud storage cp "gs://prototypes-498523-linkedin-post-model/2026-10-19/posts/*.parquet" data/raw/
```

Source: `gs://prototypes-498523-linkedin-post-model/2026-10-19/` (GCP project `prototypes-498523`). The same bucket holds the model outputs, results, baselines and raw Apify activity. Its own `README.md` describes them.

```python
from linkedin_analysis.data import load_all, load_posts

posts = load_posts("1k-10k")   # one band
everything = load_all()        # both bands, with a `band` column
```

**Imports on this Mac:** Python 3.13+ skips `.pth` files flagged as hidden, and
macOS keeps re-flagging the ones uv creates for the editable install. So don't
rely on that install. Scripts in `scripts/` add `src/` to `sys.path` themselves,
and pytest is configured with `pythonpath = ["src"]`. For a REPL or notebook:

```bash
PYTHONPATH=src uv run python
```

## Columns

Both files have the same 29 columns. Each row is one post, and `urn` is unique.

### Identity

| Column | Type | Description |
|---|---|---|
| `urn` | str | LinkedIn activity URN, e.g. `urn:li:activity:7513342469367996416`. Primary key. |
| `author` | str | Author's profile URL. |
| `name` | str | Author's display name. |
| `pid`, `aid` | str | Internal hashed IDs from the collection pipeline. |
| `source` | str | Always `apify`. |

### Account

| Column | Type | Description |
|---|---|---|
| `followers` | float | Author's follower count at scrape time. |
| `usual_past` | float | Median reactions on the author's **earlier** posts, set only when there are at least 3. Use this one in predictive models because it does not leak future data. Null for about 19% of rows (16% in 10k–20k). |
| `usual` | float | Median reactions across all of the author's collected posts, including later ones. Use it for description, not for prediction. |

### Content

| Column | Type | Description |
|---|---|---|
| `body` | str | Full post text (median about 1,000 characters). |
| `words` | int | Word count of `body` (8 – about 590, median about 155). |
| `media` | str | `text`, `image`, `images` (carousel), `video` or `document`. |
| `quote` | bool | True if the post quotes or reshares another post (about 11%). |
| `shot` | str | Filename of the post's first image or video thumbnail, e.g. `ap_<id>.jpg`. Null for `text` and `document` posts. The image files themselves are not included. |
| `action` | bool | Always False in this release. |
| `dossier` | str | The exact text the LLM labeler (Jev) read: `Media attached: <media>` followed by `Post text:` and the body. |

### Timing

| Column | Type | Description |
|---|---|---|
| `posted` | datetime (UTC) | When the post was published. |
| `posted_ms` | int | `posted` as Unix milliseconds. |
| `hour_pt` | int | Hour of day in Pacific Time (0–23). |
| `weekday` | float | Day of week in Pacific Time, **0 = Monday** … 6 = Sunday. |
| `scraped` | datetime (UTC) | When the post was collected. |
| `age` | float | Days between posting and scraping (3 – 92). Posts under 3 days old were left out so that engagement had time to settle. |
| `date` | str | LinkedIn's relative timestamp at scrape time (`3d`, `1w`, `1mo` and so on). |

### Engagement and labels

| Column | Type | Description |
|---|---|---|
| `reactions` | int | Total reactions (likes and the other reaction types). The main outcome. |
| `comments` | int | Comment count. |
| `reposts` | int | Repost count. |
| `pct` | float | Percentile rank of `reactions` within the band (0 – 1). |
| `hit` | int (0/1) | 1 if the post is in the top 5% of its band by reactions. |
| `viral` | int (0/1) | 1 if the post is in the top 1% of its band by reactions. |

## Things to keep in mind

- **Engagement is heavy-tailed.** Most posts get only a few reactions, and the maximum is 1,274 in 1k–10k and 18,151 in 10k–20k. Work with `pct`, ranks or log scales instead of raw means.
- **Post age varies** from 3 to 92 days. Older posts have had more time to collect reactions, although most LinkedIn engagement arrives in the first few days.
- **Authors are clustered.** Authors have up to 30 posts each, so split train and test sets by `author` to avoid leaking author style or audience size.
- **Account strength explains much of the signal.** That is why every label here compares a post with the same author's usual post, and only the post's content is used to predict.
- **Time zone:** `hour_pt` and `weekday` use Pacific Time even though many authors are elsewhere.

## Related material

- Code and method: GitHub `Vela-Eng-Lab/social-posts`, `_research/post_model` (README sections v3 to v3.3)
- Write-up: Vela wiki, *Learnings > Social Network Virality Prediction*
