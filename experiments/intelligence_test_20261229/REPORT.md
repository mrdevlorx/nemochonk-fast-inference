# MMLU-Pro follow-up — hard reasoning/knowledge check (2026-12-29)

## Result

The hard MMLU-Pro sample does **not** show a statistically clear general
intelligence deficit, but it also cannot rule one out. The point estimate is
1.59 percentage points lower for the current NVFP4-head production core than
for the official TP1 reference.

| Arm | Correct / 1,260 | Accuracy |
| --- | ---: | ---: |
| current production, NVFP4-head `0036/0037` | 912 | **72.381 %** |
| official TP1 base `202612261340` | 932 | **73.968 %** |
| paired difference, current − official | −20 / 1,260 | **−1.587 pp** |

Paired task-clustered bootstrap 95 % CI: **−4.048 … +0.794 pp** (20,000
replicates, all three seed outcomes per sampled task). Therefore this sample
does **not** establish a difference at the 95 % level; conversely, the CI still
allows a deficit of about four percentage points. It is not evidence of
equivalence.

Per-seed accuracies (fixed seeds, same 420 tasks):

| Seed | Current | Official |
| ---: | ---: | ---: |
| 8101 | 73.571 % | 73.333 % |
| 8102 | 72.381 % | 74.048 % |
| 8103 | 71.190 % | 74.524 % |

The three seed means are not independent benchmark samples; they are repeated
sampled generations for the same tasks. They are shown for transparency. All
1,260 requests per arm returned HTTP 200; zero responses were unparseable.

## What was tested

This is a broader, harder **knowledge and reasoning multiple-choice test**, not
an IQ test. The frozen protocol is [PROTOCOL.md](PROTOCOL.md).

- Public `TIGER-Lab/MMLU-Pro` test split, MIT, revision
  `b189ec765aa7ed75c8acfea42df31fdae71f97be`.
- Fixed stratified sample: 30 questions from each of 14 categories, 30 × 14 =
  **420 questions**, three seeds 8101/8102/8103, temperature 1.0,
  `max_tokens=256`, `thinking_token_budget=128`.
- 14 categories cover mathematics, physics, chemistry, computer science,
  engineering, biology, health, economics, business, law, history, philosophy,
  psychology and other.
- The prompt shows only the question and its labeled options. The answer is
  not shown. The scorer parses the returned option letter from the content
  field; invalid parsing would count as wrong. No answers were removed or
  re-sampled after the run.
- Endpoint sequence: current production served first, then official TP1, then
  production was restored to `0036` / `0037`; `/health` returned 200 at the end.
  All request count, HTTP status, request/response text and scores are in
  [results/](results/).

## Categories (descriptive, unadjusted)

Full table: [summary/mmlu_pro_categories.csv](summary/mmlu_pro_categories.csv).

| Category | Current | Official | Difference (pp) | 95 % task-bootstrap CI |
| --- | ---: | ---: | ---: | --- |
| biology | 93.33 % | 90.00 % | +3.33 | 0.00 … +8.89 |
| business | 72.22 % | 73.33 % | −1.11 | −10.00 … +6.67 |
| chemistry | 74.44 % | 72.22 % | +2.22 | −5.56 … +10.00 |
| computer science | 75.56 % | 75.56 % | 0.00 | −8.89 … +6.67 |
| economics | 85.56 % | 83.33 % | +2.22 | −5.56 … +11.11 |
| engineering | 58.89 % | 61.11 % | −2.22 | −10.00 … +5.56 |
| health | 78.89 % | 83.33 % | −4.44 | −15.56 … +5.56 |
| history | 50.00 % | 54.44 % | −4.44 | −15.56 … +5.56 |
| law | 66.67 % | 72.22 % | −5.56 | −17.78 … +6.67 |
| math | 77.78 % | 83.33 % | −5.56 | −15.56 … +3.33 |
| other | 71.11 % | 65.56 % | +5.56 | −2.22 … +12.22 |
| philosophy | 82.22 % | 83.33 % | −1.11 | −7.78 … +4.44 |
| physics | 61.11 % | 63.33 % | −2.22 | −14.44 … +10.00 |
| psychology | 65.56 % | 74.44 % | −8.89 | −16.67 … −2.22 |

The psychology interval is the only category interval excluding zero, but this
is one of 14 unadjusted comparisons and should not be treated as a confirmed
domain deficit. It is a candidate for a larger replication, not a diagnosis.

## Interpretation

- On this broader test, current production is **1.6 pp lower in point estimate**
  but the uncertainty includes both no difference and a meaningful deficit.
  "Intelligence is identical" is not established.
- The earlier 27.12. easy task bank found no detectable gap (BFCL-simple,
  HumanEval, GSM8K). This harder sample is more compatible with a small
  capability gap, but still does not prove one.
- The PPL gap (5.20 % on the independent corpus) is a sensitive measure of
  probability calibration over held-out text. A 5 % PPL difference does not
  imply a 5 % drop in question-answering accuracy; here the observed point
  drop is 1.6 pp with wide uncertainty.
- **Scope limits:** public benchmark, possible training contamination; one
  benchmark; official reference is TP1, not TP2; no official BF16 master; T=1
  sampling nondeterminism; three seeds; 30 questions per category is small;
  multiple category tests are unadjusted. This is not an IQ score.

## Artifacts

- [PROTOCOL.md](PROTOCOL.md): frozen sample, prompt, seeds, parser and
  confidence interval plan before requests.
- [data/mmlu_pro_sample.json](data/mmlu_pro_sample.json): 420 questions with
  answers and source hash; only questions/options are sent to the model.
- [results/mmlu_pro_current-nvfp4-0036.json](results/mmlu_pro_current-nvfp4-0036.json),
  [results/mmlu_pro_official-base-tp1.json](results/mmlu_pro_official-base-tp1.json):
  all raw responses and scores.
- [summary/mmlu_pro_summary.json](summary/mmlu_pro_summary.json),
  [summary/mmlu_pro_categories.csv](summary/mmlu_pro_categories.csv),
  [summary/mmlu_pro_per_task.csv](summary/mmlu_pro_per_task.csv),
  [summary/mmlu_pro_seeds.csv](summary/mmlu_pro_seeds.csv).
- [scripts/](scripts/): sample builder, runner and paired analysis.

_Stand: 2026-12-29. Production restored to NVFP4-head core `0036/0037`._
