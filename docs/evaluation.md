# Evaluation

Run: `cd backend && python -m scripts.evaluate` (retrieval and gate, no LLM, no network, no cost).
Add `--generate --delay 5` to also check answers with your configured LLM (uses your free quota; slow on purpose).
Output goes to `backend/data/eval/report.{md,json}` (and `answers.jsonl` for `--generate`) and is git-ignored.

## Dataset

`backend/data/eval/questions.jsonl`: 52 questions, written against the seven indexed documents.

| Kind | Count | What it tests |
|---|---|---|
| Answerable | 42 | refunds (17), citizen charter (5), amenities (6+1), reservation (3), Railways Act (8), plus 2 terse "typed on a phone" queries |
| Unanswerable, railway-related but not in the documents | 6 | pets, Tatkal opening time, luggage weight in kg, Wi-Fi, hotels, train speed |
| Unanswerable, off topic | 4 | passport, visa, cricket, code |

**Labels are checked, not trusted.** An answerable question names its expected documents and an `evidence` regex; its relevant
chunks are those chunks of the expected documents whose text matches. An unanswerable question carries an `absent` regex that
must match *no* chunk, so abstaining is provably the right behaviour. `validate_labels` (run by the CLI and by a unit test against the
real index) fails if any label stops holding, for example after re-chunking or re-ingestion.

## Metrics

| Metric | Meaning |
|---|---|
| precision@k | relevant chunks in the top k, divided by k (low is normal when only 1 or 2 chunks are relevant) |
| recall@k | share of *all* relevant chunks found in the top k (capped below 1 when more than k are relevant) |
| hit@k | at least one relevant chunk in the top k (the number that matters most for answering) |
| MRR | mean of 1/rank of the first relevant chunk |
| doc_hit@k | an expected *document* appears in the top k (looser than chunk-level) |
| answerable_pass_rate / correct_abstention_rate | how often the relevance gate lets real questions through / stops unanswerable ones |

The gate is evaluated *offline*: one gate-open retrieval per question gives the ranking and the two gate signals (best cosine, best
query-term coverage), and any threshold pair is then applied to those, so a full sweep costs nothing.

## Results with the stand-in embedder (`local-hash-v1`)

These were measured with the deterministic, word-matching stand-in used while building, **not** the production MiniLM model (the
build sandbox cannot download it). Treat them as a lower bound and as proof the harness works; rerun with MiniLM before quoting them.

| mode | MRR | P@1 | P@5 | R@5 | hit@1 | hit@5 | doc_hit@5 |
|---|---|---|---|---|---|---|---|
| vector | 0.704 | 0.667 | 0.219 | 0.662 | 0.667 | 0.762 | 0.976 |
| bm25 | 0.709 | 0.643 | 0.262 | 0.764 | 0.643 | 0.810 | 1.000 |
| hybrid (RRF, default) | 0.722 | 0.667 | 0.262 | 0.764 | 0.667 | 0.810 | 0.976 |
| hybrid (weighted) | 0.710 | 0.643 | 0.262 | 0.764 | 0.643 | 0.810 | 0.976 |

Reading it: hybrid is marginally best on MRR, but 42 questions cannot separate these modes with confidence (one question is
2.4 points of hit rate); the honest conclusion is "hybrid is not worse, and recovers misses that either side has alone". The right
*document* is nearly always found (97.6 to 100%); the weaker number is picking the right *chunk*.

**Error analysis (8 misses out of 42).** The misses share patterns that a real embedding model should mostly fix, which is exactly
what the rerun will show: numerals versus words ("48 hours" asked, "forty eight hours" written in the rules), paraphrase ("train got
cancelled" versus "Cancellation of Train"), and a short query ("tickets cannot be cancelled online" outranked by longer refund chunks).
A cheap candidate fix to test later is mapping number words to digits in both query and chunk text.

**Gate.** With the shipped defaults (cosine 0.35, coverage 0.25) the gate abstained on 100% of unanswerable questions but also
blocked about half of the answerable ones (35.7% answered with a relevant chunk). The best setting on this embedder was cosine 0.20 with
coverage 0.25: 78.6% answered with a relevant chunk (the ceiling is 81%) and 90% correct abstention (the one question let through is
"speed limit of Vande Bharat in km per hour": the documents do describe Vande Bharat, so topic words match even though no speed
is stated. A word-overlap gate cannot tell "mentions the topic" from "answers the question"; that is what the model's own
`INSUFFICIENT_CONTEXT` refusal is for, and `--generate` measures it). **This threshold does not transfer:** cosine scores
from MiniLM are distributed differently, so the shipped defaults were *not* changed. Calibrate on the real model:
`python -m scripts.evaluate` and copy the "best gate setting" into `SIMILARITY_THRESHOLD` / `MIN_COVERAGE`.

## What this evaluation does not show

* **Answer quality with a real LLM** has not been measured here (no key in the build environment). `--generate` measures
  over-refusal, abstention on unanswerable questions, citation presence, invalid `[S#]` markers and whether the cited document is
  the right one. It does **not** prove each sentence is supported by its citation; that needs human reading of `answers.jsonl`.
* **Small, author-written dataset.** 52 questions written by the system's builder are likely easier than real user phrasing, and
  have no confidence intervals. Add real questions as they arrive.
* The knowledge base is seven documents whose `status` is still `uncertain` and whose URLs are not yet recorded.
