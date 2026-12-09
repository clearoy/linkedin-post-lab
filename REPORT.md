# What drives reactions, comments, reposts and the mix

Internal research. Do not share outside Vela and do not publish.

**Question.** Which content properties drive reactions, comments and reposts, does each kind of engagement
want a different post, and how well can a short scorecard of yes/no questions predict each one?

**Data.** 15,331 posts by 832 LinkedIn authors (1k–20k followers, July–October 2026), each answered on 188
questions: 173 asked of Jev (P(yes) per post) and 15 text checks, plus post length. Authors are split
into 667 train authors (5 cross-validation folds) and 165 held-out authors, who are used once, at the end.

Code: [src/linkedin_analysis/pipeline.py](src/linkedin_analysis/pipeline.py) (run with
[scripts/run_labels.py](scripts/run_labels.py)). Results: [results/](results/).

---

## Summary

1. **One recipe drives reactions, comments, reposts and hits.** Naming people, crediting others,
   achievements, personal stories and longer posts lift all three counts. Short posts and a single block
   of text lower all three. The reactions, comments and hit scorecards share the same core: an own
   career milestone, crediting or naming people, and a personal experience.
2. **Reposts are partly different.** Job openings, "apply or join" invitations, application instructions
   and links to outside resources get about **1.1–1.3× more reposts** while their reactions stay flat or
   fall. The reposts scorecard is built on naming people, "apply or join" invitations and job
   requirements (reposts are zero on 71% of posts, so only 7 questions carry weight).
3. **There is a trade-off between applause and conversation.** Asking the reader a question, pointing
   out a problem or a risk of a technology and acknowledging a trade-off raise **comments per reaction**
   by 1.13–1.21×, but they do not raise reactions (several lower them). Gratitude, events and stories do
   the opposite: many more reactions, fewer comments per reaction.
4. **Asking for comments does not reliably get more comments.** "Asks readers to leave a comment" moves
   comments vs usual by 1.15×, not confirmed on held-out authors; its clear effect is on the *mix*
   (comments per reaction, 1.16×, confirmed) with reactions unchanged.
5. **The ratio labels mostly mirror reactions.** Reposts per reaction moves opposite to reactions
   (within-author correlation −0.74), so its scorecard mostly finds what *lowers reactions*. Read the mix
   labels as "what kind of response", not as "more of something".
6. **A scorecard of at most 20 questions per label beats reading the words directly.** Held-out accuracy
   ranges from 55.6% (comments per reaction) to 69.7% (hit). Each scorecard beats a TF-IDF model of the
   post's words, clearly for reactions (+2.0 points) and hit (+4.4); the other gaps are within noise.

---

## 1. The labels

Six labels, all built from the three raw counts (reactions, comments, reposts). Every label is "higher is better", and every comparison is between posts by the same author.

| Label | Definition | Notes |
|---|---|---|
| Reactions vs usual | log((reactions + 2) / (usual + 2)) | The scorecard's label. *Usual* = median of the author's 12 posts nearest in time, excluding the post. |
| Comments vs usual | log((comments + 1) / (usual + 1)) | Comments are 0 on 48% of posts (median 1). |
| Reposts vs usual | log((reposts + 1) / (usual + 1)) | Reposts are 0 on 71% of posts (median 0). |
| Comments per reaction | log((comments + 1) / (reactions + 2)) | Conversation vs applause. |
| Reposts per reaction | log((reposts + 1) / (reactions + 2)) | Passed on vs applauded. |
| Hit | reactions ≥ 2× usual | 17% of posts. |

**Likes on their own are not available.** `reactions` is the total of all six reaction types; the scrape
stored no split by type. There are also no impressions and no comment text.

**How the labels relate** (Spearman correlation within author):

| | React | Comm | Repost | Comm/react | Repost/react | Hit |
|---|---|---|---|---|---|---|
| React | — | +0.54 | +0.38 | −0.39 | −0.74 | +0.61 |
| Comm | +0.54 | — | +0.25 | +0.43 | −0.39 | +0.39 |
| Repost | +0.38 | +0.25 | — | −0.13 | +0.15 | +0.33 |
| Comm/react | −0.39 | +0.43 | −0.13 | — | +0.35 | −0.22 |
| Repost/react | −0.74 | −0.39 | +0.15 | +0.35 | — | −0.45 |
| Hit | +0.61 | +0.39 | +0.33 | −0.22 | −0.45 | — |

- A post that does well on reactions usually does well on comments (0.54), and less often on reposts (0.38).
- Hit is a coarse version of reactions (0.61): it only asks whether the post reached 2× usual.
- Comments per reaction rises with comments (+0.43) but falls with reactions (−0.39): it measures the mix.
- Reposts per reaction is mostly *reactions reversed* (−0.74): reposts rarely move, so the ratio moves
  when reactions do.

---

## 2. Which questions matter for which label

Each question is tested alone, as for reactions: posts that have it (P(yes) ≥ 0.5) vs the same author's
posts without it, on train authors; BH q < 0.05 passes; **confirmed** = same direction on held-out authors.

| Label | Questions that pass on train (of 188) | Confirmed on held-out authors |
|---|---|---|
| Reactions vs usual | 107 | 77 |
| Comments vs usual | 124 | 57 |
| Reposts vs usual | 98 | 44 |
| Comments per reaction | 100 | 56 |
| Reposts per reaction | 129 | 96 |
| Hit | 95 | 71 |

In the tables below, numbers are × the author's usual (all authors). ⁿ = not confirmed on held-out authors.

### 2a. Good for everything (confirmed in the same direction on reactions, comments and reposts)

14 questions. All but the last two help.

| Question | Share of posts | Reactions | Comments | Reposts | Comments per reaction | Reposts per reaction |
|---|---|---|---|---|---|---|
| Credits specific people for the author's own achievement | 4% | 1.91× | 1.61× | 1.20× | 0.86×ⁿ | 0.64× |
| Names three or more people | 9% | 1.60× | 1.35× | 1.27× | 0.85× | 0.79× |
| Expresses pride in own or team's work | 8% | 1.53× | 1.38× | 1.10× | 0.91×ⁿ | 0.73× |
| Names or tags at least two people | 14% | 1.48× | 1.26× | 1.19× | 0.85× | 0.81× |
| Mentions working with a named person or company | 14% | 1.37× | 1.17× | 1.14× | 0.86×ⁿ | 0.84× |
| Announces an achievement (award, funding, milestone) | 13% | 1.35× | 1.30× | 1.09× | 0.96×ⁿ | 0.82× |
| Mentions a specific place | 38% | 1.33× | 1.16× | 1.10× | 0.87× | 0.84× |
| A word in capitals | 79% | 1.18× | 1.19× | 1.12× | 1.01×ⁿ | 0.95×ⁿ |
| Mentions own company, product or project | 43% | 1.17× | 1.10× | 1.11× | 0.94×ⁿ | 0.94× |
| Over 250 words (text check) | 24% | 1.17× | 1.22× | 1.09× | 1.05×ⁿ | 0.93×ⁿ |
| A list of three or more items | 43% | 1.10× | 1.11× | 1.14× | 1.01×ⁿ | 1.03×ⁿ |
| Contrasts two or more things | 67% | 1.09× | 1.17× | 1.05× | 1.08×ⁿ | 0.97×ⁿ |
| One block of text, no line breaks (text check) | 14% | 0.72× | 0.74× | 0.86× | 1.03×ⁿ | 1.20× |
| Under 80 words (text check) | 27% | 0.71× | 0.71× | 0.84× | 1.01×ⁿ | 1.17× |

**Length** (per doubling of words, up to 120): reactions 1.20×, comments 1.19×, reposts 1.09×, comments
per reaction 0.99× (no effect), reposts per reaction 0.92×. Longer posts get more of everything, in the
same proportions.

### 2b. Applause: many reactions and comments, but few reposts

| Question | Share of posts | Reactions | Comments | Reposts | Comments per reaction | Reposts per reaction |
|---|---|---|---|---|---|---|
| Own career milestone (new job, promotion, anniversary) | 2% | 2.03× | 2.18× | 1.06×ⁿ | 1.05×ⁿ | 0.53× |
| Thanks a person or group | 11% | 1.59× | 1.27× | 1.07×ⁿ | 0.81× | 0.68× |
| Story about one person's experience | 16% | 1.50× | 1.41× | 1.00×ⁿ | 0.94× | 0.67× |
| Author attended or spoke at an event | 17% | 1.49× | 1.20× | 1.07×ⁿ | 0.81× | 0.72× |
| A personal experience of the author's own | 37% | 1.42× | 1.29× | 1.00×ⁿ | 0.91×ⁿ | 0.71× |

Personal and people posts are what the network *responds to*, and a milestone gets twice the comments
("congratulations"), but nobody passes them on: reposts stay at the author's usual.

### 2c. Conversation: more comments per reaction

The strongest confirmed effects on comments per reaction. None of them raises reactions.

| Question | Share of posts | Reactions | Comments | Reposts | Comments per reaction | Reposts per reaction |
|---|---|---|---|---|---|---|
| A limitation, risk or failure of a technology or AI | 19% | 0.90×ⁿ | 1.09× | 1.01×ⁿ | 1.21× | 1.12× |
| Asks readers to leave a comment | 11% | 0.99×ⁿ | 1.15×ⁿ | 1.02×ⁿ | 1.16× | 1.03×ⁿ |
| Points out a problem, gap or risk | 63% | 0.94×ⁿ | 1.08×ⁿ | 1.03×ⁿ | 1.15× | 1.09× |
| Ends asking the reader's own experience or opinion | 16% | 0.96×ⁿ | 1.11× | 0.99×ⁿ | 1.15× | 1.04×ⁿ |
| Asks readers to respond or share their view | 26% | 0.95×ⁿ | 1.10×ⁿ | 1.02×ⁿ | 1.15× | 1.06× |
| A difficulty affecting a group of people | 52% | 0.92×ⁿ | 1.06×ⁿ | 1.01×ⁿ | 1.15× | 1.10× |
| Asks the reader a direct question | 37% | 0.92× | 1.06×ⁿ | 1.00×ⁿ | 1.14× | 1.08× |
| Acknowledges a limitation or trade-off | 46% | 1.00×ⁿ | 1.14× | 0.99×ⁿ | 1.13× | 0.99×ⁿ |

Questions and problems change the *kind* of response: a bit fewer people react, a few more reply.
In absolute terms they rarely add comments (most "Comments" cells are not confirmed); the confirmed
gains are a technology's limitation or risk (1.09×), ending with a question about the reader's experience
(1.11×) and acknowledging a trade-off (1.14×).
The gratitude and event posts in 2b have the lowest comments per reaction (0.81×).

### 2d. Passed on: more reposts, not more reactions

| Question | Share of posts | Reactions | Comments | Reposts | Comments per reaction | Reposts per reaction |
|---|---|---|---|---|---|---|
| Lists job qualifications or requirements | 7% | 1.08×ⁿ | 0.96×ⁿ | 1.27× | 0.91×ⁿ | 1.18× |
| Announces a job opening | 8% | 0.97×ⁿ | 0.85× | 1.21× | 0.89×ⁿ | 1.26× |
| Tells the reader how to apply | 11% | 0.99×ⁿ | 0.96×ⁿ | 1.20× | 0.97×ⁿ | 1.20× |
| Specifies who it is for (experience level, location…) | 15% | 1.03×ⁿ | 0.98×ⁿ | 1.16× | 0.95×ⁿ | 1.12× |
| Asks the reader to act outside LinkedIn (click, register…) | 27% | 0.97×ⁿ | 0.97×ⁿ | 1.15× | 1.00×ⁿ | 1.19× |
| Invites the reader to apply, sign up or join | 22% | 0.94×ⁿ | 0.94×ⁿ | 1.13× | 1.00×ⁿ | 1.20× |
| Points to an outside resource (guide, podcast, article) | 34% | 0.92× | 0.96×ⁿ | 1.12× | 1.04×ⁿ | 1.21× |
| Gives tips or recommended actions | 55% | 0.93× | 0.98×ⁿ | 1.05× | 1.06×ⁿ | 1.13× |

Opportunities and resources are content people forward to someone else ("this job is for you"). They
are not what people react to. A post written to be shared should be judged by reposts, not reactions.

**Generic advice is the exception that only looks good on the ratio.** Advice not tied to the author's
experience (34% of posts) has reposts per reaction 1.20×, but reposts vs usual 0.99×ⁿ: it does not get
more reposts, it gets fewer reactions (0.82×). The same holds for short posts and single blocks of text.

---

## 3. A scorecard for each label (20 questions or fewer)

For each label, the best set of questions was searched on train authors, choosing from all 188 questions (each
with the direction of its train effect): add the question that most raises out-of-fold pairwise accuracy, then
swap questions while any swap helps, at 5, 10, 15 and 20 questions. Each set gets one weight per question plus
post length (log of words, capped at 120), fitted within author with the sign fixed and an L2 (ridge) penalty
whose strength is chosen by cross-validation; the size kept is the smallest within 0.1 point of the best
cross-validated accuracy. Held-out authors are scored once.

**Pairwise accuracy** = for two posts by the same author whose label differs by at least 0.1, how often the
higher-scoring one is higher on that label (50% = coin flip). **TF-IDF** = single words and word pairs of the
post, ridge regression, fitted and tested the same way.

| Label | Questions | CV accuracy | Held-out [95% range] | TF-IDF CV | TF-IDF held-out | Scorecard − TF-IDF (held-out) |
|---|---|---|---|---|---|---|
| Reactions vs usual | 13 | 61.0% | 60.9% [58.6, 63.2] | 58.4% | 58.9% | **+2.0 [+0.3, +3.8]** |
| Comments vs usual | 14 | 60.1% | 60.3% [57.6, 62.9] | 56.9% | 59.3% | +1.1 [−1.6, +3.6] |
| Reposts vs usual | 7 | 62.5% | 63.4% [59.6, 67.0] | 57.4% | 60.7% | +2.7 [−1.2, +6.8] |
| Comments per reaction | 15 | 57.8% | 55.6% [53.8, 57.4] | 54.8% | 54.4% | +1.2 [−1.1, +3.5] |
| Reposts per reaction | 12 | 60.2% | 60.1% [58.2, 62.1] | 57.1% | 58.8% | +1.4 [−0.9, +3.5] |
| Hit | 18 | 69.2% | 69.7% [66.2, 73.2] | 64.3% | 65.3% | **+4.4 [+1.1, +7.5]** |

- **Questions** counts those with a non-zero weight (the search may keep a question that ends at 0).
- **Comments per reaction is the hardest** (55.6%): it is the ratio of two noisy counts.
- **Hit looks easiest** because its pairs are one hit and one non-hit post, which are far apart; it is not
  comparable with the other rows.
- **The six scorecards use 57 different questions** (49 Jev questions and 8 text checks). Only the own career
  milestone is in five of them; 43 questions are used by one label only.

### The questions each scorecard uses

Weights are per answer (P(yes) 0 → 1), on that label's own log scale (for hit, the change in the chance of a
hit: +0.10 = 10 percentage points). Length is per doubling of words, up to 120.

**Reactions vs usual (13):** own career milestone +0.69 · credits others for the author's own achievement
+0.48 · names three or more people +0.33 · life outside work +0.32 · an event that has finished +0.18 ·
excited about what's next +0.17 · mentions a job title +0.10 · an animal +0.09 · funding or investment
+0.08 · first line has a number +0.05 · promotes an event −0.03 · has a link −0.10 · points out a problem
or gap −0.24 · length +0.16.

**Comments vs usual (14):** own career milestone +0.81 · thanks a person or group +0.18 · a personal
experience +0.12 · starts with a lowercase letter +0.12 · a company raised funding +0.11 · the author's
emotion +0.08 · ends asking the reader's experience +0.08 · over 250 words +0.08 · compares named companies
or products +0.08 · a first-person opinion +0.07 · emoji as list markers +0.07 · a hashtag +0.03 · quotes a
named source +0.02 · a bulleted list +0.01 · length +0.11.

**Reposts vs usual (7):** names three or more people +0.25 · invites the reader to apply or join +0.18 ·
lists job requirements +0.11 · compares named companies or products +0.04 · a company raised funding +0.04
· cutting costs +0.03 · something happening today (about 0) · length +0.06.

**Comments per reaction (15):** asks readers to reply with a keyword +0.32 · a limitation or risk of a
technology +0.19 · a difficulty affecting a group +0.14 · own career milestone +0.13 · starts with a
lowercase letter +0.08 · a question mark +0.08 · ends asking the reader's experience +0.07 · first line is
a question +0.05 · mentions AI +0.03 · an animal −0.02 · life outside work −0.05 · names three or more
people −0.11 · opens in a specific moment −0.12 · a hashtag −0.13 · working with a named person or company
−0.23 · length −0.03.

**Reposts per reaction (12):** includes a link +0.19 · how a team uses a product +0.17 · a limitation or
risk of a technology +0.14 · a step-by-step framework +0.11 · AI governance or policy +0.07 · under 80 words
+0.06 · bullet or numbered lines +0.03 · uses "I" −0.01 · first line has a number −0.04 · names a company
−0.13 · a personal experience −0.38 · own career milestone −0.64 · length −0.06. Mostly "not personal",
which is mostly "fewer reactions".

**Hit (18):** own career milestone +0.24 · names three or more people +0.14 · credits others +0.09 · thanks
a person or group +0.08 · story about one person +0.08 · an animal +0.06 · a personal experience +0.06 ·
opens with a named company, product or person +0.06 · funding +0.05 · a word in capitals +0.03 · a public
shout-out +0.02 · a named company with a quantified result +0.01 · bullet lines (about 0) · one block of
text −0.02 · an analogy −0.03 · explains how a technology works −0.07 · professional advice −0.07 ·
summarises an outside source −0.08 · length +0.03.

---

## 4. What this means for writing a post

| Goal | Write | Avoid | Use |
|---|---|---|---|
| More reactions, comments and hits | People by name, credit, achievements, a story or experience of your own; 120+ words with line breaks | Under 80 words, one block of text, generic advice, links | The reactions, comments and hit scorecards |
| A conversation (more comments per reaction) | A problem or risk, a trade-off, a direct question about the reader's experience | Pure thanks, event recaps, hashtags | The comments-per-reaction scorecard; expect fewer reactions |
| Reach through reposts | A clear opportunity or resource: who it's for, how to apply, a link | Expecting reactions from it | The reposts scorecard |

---

## 5. Caveats

- **Association, not causation.** A job post gets reposts because it is a job, not
  necessarily because of how it is written.
- **Comments and reposts are sparse.** With 48% and 71% zeros, many same-author pairs are ties, the
  held-out ranges are wide.
- **The ratio labels are dominated by reactions.** Reposts per reaction correlates −0.74 with reactions
  within author. Effects on a ratio say what changes the *mix*; check the count columns before reading
  them as "more comments" or "more reposts".
- **One snapshot.** Counts were scraped once, 3 to 92 days after posting. Comments and reposts may arrive
  on a different schedule from reactions.
- **Searched scorecards.** Each set was chosen on train authors from many combinations, and the direction of
  every question came from all train authors, so cross-validated accuracy is a little optimistic; the
  held-out numbers are not.

## Reproduce

No Jev calls. Needs `data/raw/`, `data/jev/` and `data/derived/{labels,splits}.parquet` (see README).

```bash
uv run python scripts/run_labels.py effects        # section 2                     -> results/effects.csv
uv run python scripts/run_labels.py search all     # section 3 (15-30 min a label)  -> results/search_<label>.json
uv run python scripts/run_labels.py tfidf          # TF-IDF baseline               -> results/tfidf.json
uv run python scripts/run_labels.py keywords       # TF-IDF on 10-50 keywords      -> results/tfidf_keywords.json
uv run python scripts/run_labels.py dashboard      # section 3 table, correlations -> results/dashboard.json
uv run python scripts/run_labels.py bundle         # Evaluate tab                  -> data/derived/label_scorecards.json
```
