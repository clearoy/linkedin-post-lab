# Beyond reactions: what drives comments, reposts and the mix

Internal research. Do not share outside Vela and do not publish.

**Question.** The scorecard predicts *reactions vs the author's usual*. Do the same content
properties also drive comments and reposts, or does each kind of engagement want a different post?

**Data.** The same 15,331 posts by 832 authors, and the same 188 questions answered for every post
(173 Jev questions and 15 text checks), plus post length. **No new Jev calls ($0).** Train and held-out
authors are the same as for the scorecard (667 / 165 authors).

Script: [multilabel.py](multilabel.py). Results: [results/multilabel.json](results/multilabel.json) and
[results/multilabel_effects.csv](results/multilabel_effects.csv).

---

## Summary

1. **One recipe drives reactions, comments, reposts and hits.** Naming people, crediting others,
   achievements, personal stories and longer posts lift all three counts. Short posts and a single block
   of text lower all three. The reactions scorecard ranks comments and hits about as well as scorecards
   built for those labels (differences within ±2 points, neither significant).
2. **Reposts are partly different.** Job openings, "apply or join" invitations, application instructions
   and links to outside resources get about **1.1–1.3× more reposts** while their reactions stay flat or
   fall. A repost scorecard reaches 61.7% on reposts vs 58.9% for the reactions scorecard (+2.8 points,
   not significant: reposts are zero on 71% of posts, so there are few pairs to learn from).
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

## 3. A scorecard for each label (10 questions or fewer)

For each label, the same method as the dashboard's 5 and 10-question scorecards: candidates = questions
that passed for that label on train and are in at least 10% of train posts; signs from train; length always
included (its sign from train); greedy search + swaps by out-of-fold pairwise accuracy; sign-bounded ridge;
tested once on held-out authors. Pairwise accuracy = for two posts by the same author whose label differs
by at least 0.1, how often the higher-scoring one is higher on that label (50% = coin flip).

| Label | Own 5 | Own 10 [95% range] | Reactions 10 on this label | Own 10 minus reactions 10 | Length only |
|---|---|---|---|---|---|
| Reactions vs usual | 61.0% | 62.0% [60.0, 64.1] | 62.0% | — | 53.8% |
| Comments vs usual | 58.7% | 58.4% [55.8, 61.1] | 57.2% | +1.2 [−1.2, +3.9] | 54.3% |
| Reposts vs usual | 61.7% | 61.7% [58.0, 65.3] | 58.9% | +2.8 [−1.2, +6.6] | 56.4% |
| Comments per reaction | 55.7% | 54.7% [52.8, 56.6] | 45.3% | **+9.4 [+6.0, +12.6]** | 50.5% |
| Reposts per reaction | 60.2% | 60.1% [58.0, 62.2] | 40.1% | **+20.1 [+16.3, +23.9]** | 52.3% |
| Hit | 67.5% | 68.0% [64.3, 71.5] | 70.1% | −2.0 [−5.0, +0.6] | 55.8% |

- **For comments and hits, the reactions scorecard is about as good as a dedicated one.** There is no
  need for separate scorecards for those goals.
- **The two mix labels need their own scorecard.** The reactions scorecard is *worse than a coin flip* on
  them (45% and 40%): what earns applause lowers the share of comments and reposts.
- **Comments are the hardest to predict** (58%): most posts get 0–2 comments, so the label is noisy.
- **Hit numbers look higher** because those pairs are one hit and one non-hit post, which are far apart. They are not comparable with the other rows.
- **10 questions add little over 5.** Reactions (+1.0) and hit (+0.5) gain a little from the extra five;
  comments, reposts and the two mix labels gain nothing.

**Every scorecard fitted on every label** (held-out pairwise accuracy, %; the diagonal is the label's own):

| Scorecard fitted on ↓ / tested on → | React | Comm | Repost | Comm/react | Repost/react | Hit |
|---|---|---|---|---|---|---|
| Reactions | **62.0** | 57.2 | 58.9 | 45.3 | 40.1 | 70.1 |
| Comments | 59.3 | **58.4** | 59.0 | 47.9 | 42.9 | 66.5 |
| Reposts | 55.6 | 55.2 | **61.7** | 48.5 | 47.6 | 58.5 |
| Comments per reaction | 43.6 | 49.0 | 44.9 | **54.7** | 55.4 | 37.9 |
| Reposts per reaction | 39.7 | 43.4 | 47.0 | 54.8 | **60.1** | 33.3 |
| Hit | 61.7 | 57.9 | 58.7 | 45.6 | 40.0 | **68.0** |

Reactions, comments and hit are one family: any of
those scorecards does about as well on the others. Reposts sits a little apart, and the two mix labels
are on the other side.

### The 10 questions each scorecard chose

Weights are per answer (P(yes) 0 → 1), on that label's own log scale (0/1 for hit).
Questions with a weight of exactly 0 added nothing once the others were in and are left out.

**Reactions vs usual:** names or tags at least two people +0.28 · story about one person +0.23 · a
personal experience +0.21 · announces an achievement +0.20 · excited about what's next +0.16 · mentions a
job title +0.10 · under 80 words −0.11 · a limitation or risk of a technology −0.12 · step-by-step
framework −0.17 · points out a problem or gap −0.21 · length +0.11 per doubling.
(Close to the dashboard's 10; it differs slightly because this pool is the 188 questions every post has.)

**Comments vs usual:** a personal experience +0.21 · discusses hiring or the job market +0.16 · the
author expresses emotion +0.15 · starts with a lowercase letter +0.10 · a first-person opinion +0.07 · list
formatting +0.05 · one block of text −0.07 · under 80 words −0.12 · length +0.06 (and two at +0.01).

**Reposts vs usual:** invites the reader to apply or join +0.19 · names or tags at least two people +0.16
· small weights on gratitude, a first-person role, defining terms and AI (+0.02 to +0.04) · length +0.06.
Only 6 questions kept a weight: reposts are rare, so there is little left to learn after the first two.

**Comments per reaction:** a limitation or risk of a technology +0.18 · a problem affecting a group +0.14
· asks readers to respond +0.14 · describes a hands-on project +0.13 · a question mark +0.06 · AI +0.03 ·
own project −0.06 · opens in a specific moment −0.13 · hashtags −0.14 · working with a named person or
company −0.24 · length −0.03.

**Reposts per reaction:** points out a problem or gap +0.24 · points to an outside resource +0.23 · a
specific professional role −0.05 · first line has a number −0.05 · a personal experience −0.43 ·
length −0.10. Mostly "not personal", which is mostly "fewer reactions".

**Hit:** gratitude or well-wishes +0.12 · names or tags at least two people +0.10 · story about one person
+0.10 · hiring or job market +0.07 · a personal experience +0.07 · opens with a named person, company or
product +0.06 · first-person role +0.06 · emoji in the body +0.02 · has a link −0.05 · professional
advice −0.09 · length +0.04 per doubling (change in the chance of a hit: +0.12 = 12 percentage points).

---

## 4. What this means for writing a post

| Goal | Write | Avoid | Use |
|---|---|---|---|
| More reactions, comments and hits | People by name, credit, achievements, a story or experience of your own; 120+ words with line breaks | Under 80 words, one block of text, generic advice, links | The current scorecard |
| A conversation (more comments per reaction) | A problem or risk, a trade-off, a direct question about the reader's experience | Pure thanks, event recaps, hashtags | The comments-per-reaction scorecard; expect fewer reactions |
| Reach through reposts | A clear opportunity or resource: who it's for, how to apply, a link | Expecting reactions from it | The reposts scorecard |

---

## 5. Caveats

- **Association, not causation.** As in the main report: a job post gets reposts because it is a job, not
  necessarily because of how it is written.
- **Comments and reposts are sparse.** With 48% and 71% zeros, many same-author pairs are ties, the
  held-out ranges are wide, and the reposts result (+2.8 points over the reactions scorecard) is not
  significant.
- **The ratio labels are dominated by reactions.** Reposts per reaction correlates −0.74 with reactions
  within author. Effects on a ratio say what changes the *mix*; check the count columns before reading
  them as "more comments" or "more reposts".
- **One snapshot.** Counts were scraped once, 3 to 92 days after posting. Comments and reposts may arrive
  on a different schedule from reactions.
- **Searched scorecards.** The 5 and 10-question sets were chosen on train authors from many combinations,
  so their train accuracy is optimistic; the held-out numbers are not.

## Reproduce

```bash
uv run python research/multilabel.py effects
for l in reactions comments reposts comment_share repost_share hit; do
  uv run python research/multilabel.py fit $l; done
uv run python research/multilabel.py combine
```

Needs `data/processed/jev/jev_questions.csv` (`scripts/combine_jev.py`). No Jev calls.

The dashboard's Scorecard tab uses a later search that lets every label choose its best set of at most 20 questions from
all 188 (not only the questions that passed for that label and appear in 10% of posts), plus a TF-IDF baseline per label:

```bash
for l in reactions comments reposts comment_share repost_share hit; do
  uv run python research/multilabel.py fitall $l; done
uv run python research/multilabel.py tfidf
uv run python research/multilabel.py dashboard   # writes research/results/dashboard_labels.json
uv run python research/multilabel.py bundle      # writes data/processed/research/label_scorecards.json (Evaluate tab)
```
