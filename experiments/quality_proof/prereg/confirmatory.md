# Confirmatory protocol: NVFP4 vs MXFP8 target head (frozen before data collection)

Frozen: 2026-12-27 05:47 UTC. This file, the data hashes below, and the scripts are
committed before any confirmatory evaluation request is sent to any model.

## Question and compared cores

Primary question: on the same dual-weight NVFP4-Spark dense recipe, does an
MXFP8 target `lm_head` beat the current NVFP4 target head enough to replace it
for tool-heavy workloads?

The two cores differ only in the target-head quantization branch in
`recipes/hyperflare_recipes/recipes/mistral5/weights.py`
(`NEMOCHONK_TARGET_HEAD_MXFP8=1` selects `mxfp8_draft_head`; default remains
`nvfp4_draft_head`). Dense weights, MTP draft head, serving flags and TP2 layout
are the same.

| Arm | Core on luna | Core on anna |
| --- | --- | --- |
| `dual-nvfp4-0036` (current default, reference) | `gb10-tp2-202612250036` | `gb10-tp2-202612250037` |
| `dual-mxfp8-head` (candidate) | `gb10-tp2-202612270540` | `gb10-tp2-202612270543` |

Official Mistral base is not part of the head-selection contrast. It is measured
only as an external quality reference on the new corpus (TP1 control
`gb10-tp1-202612261340` on luna, where an independent single-host run is
available). The previous study's official-vs-Spark gap therefore remains an
external limitation, not something this experiment can erase.

All observations made before this timestamp (the 25./26.12. studies, the
erratum that core 2258 has an MXFP8 target head, and the raw-logit
cross-checks) are exploratory and do not count as confirmatory evidence. The
new source slices and BFCL questions below were not scored before this file was
frozen.

## Frozen inputs

Derived data (tokenization is model-independent for these cores):

- `data/confirmatory_ppl_windows.json` sha256
  `c5ea223628f7c29b24c455e6ff067cdbab85b424836e28452a5dede1f246eda3`
  - 16 windows, four per domain, 128-token context + 512 scored target tokens
    each: **8,192 scored tokens**, four times the earlier 2,048.
  - Domains: WikiText-2 test chars `[12000,50000)` (disjoint from the prior
    `[0,12000)`); HumanEval tasks 024–079 prompt+canonical solution; GSM8K test
    items 024–223 question+worked answer; BFCL v3 multiple items
    `multiple_0..multiple_79` question+reference answer. The BFCL simple task
    bank is not used as PPL tool text.
  - Window token-sequence content hash (also stored in the JSON):
    `6f5b0c13674ae5c7fdae015dec1a0e863f30cde4f5514c958bd9c68999efcf48`.
- `data/confirmatory_task_suite.json` sha256
  `399a9b16f0ec354b41243749f36a461533bcd8f408195cf4147995e9394f58b1`
  - **BFCL v3 simple**, all 400 public questions, with frozen possible answers.
  - **HumanEval** task IDs 024–063 (40 held-out tasks), executable tests.
  - **GSM8K** test items 024–123 (100 held-out items), exact numeric answer.
  - seeds **7301, 7302, 7303** (three samples per task).
- Public source files and their sha256 values are in the JSON `sources` objects
  and under `data/sources/`; BFCL is pinned to Hugging Face dataset revision
  `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda`, WikiText-2/HumanEval/GSM8K to
  the repository commits recorded by the builder.

Protocol scripts at freeze:

- `scripts/run_ppl.py` sha256
  `b4d059d8f4bd9e52aaf11370eacd4a6cbdba0f1aae7698617f92941b76dc4186`
- `scripts/run_confirmatory_tasks.py` sha256
  `600eb63ab26ee4c36fc03797e0a76142947aa99e81082a023f9897de0bfb0234`
- `scripts/quality_lib.py` sha256
  `1072a3c5769ab42c4ca99ee0d366095f2fe8f9cb03c62070744f2342a6655383`
- `scripts/build_confirmatory.py` sha256
  `b667671f1b3e7dac227b4268c9ec9f7abd6edab2f397661cd1e376694f481453`

## Measurement protocol

PPL: for each target token, POST its exact public token IDs to
`/v1/completions` with `max_tokens=1`, `logprobs=0`,
`return_tokens_as_token_ids=true` and `logprob_token_ids=[target]`; reset prefix
cache before each window. Score the returned target log-probability. No sampling
distribution is used. A missing/non-finite target or HTTP error that persists
after the runner's retries makes the PPL run invalid (abort, no decision from
partial data).

Tasks: `/v1/chat/completions`, temperature 1.0, the three fixed seeds, thinking
budgets and limits frozen in the runner: BFCL max 256/thinking 64, code max
448/thinking 64, math max 448/thinking 128. Every response (including malformed
JSON, code test failures, empty content, finish_reason length) is retained and
scored; HTTP/transport failures are retried by the common helper and remain
visible in raw results.

BFCL scoring is a **local frozen single-call checker**, not the official BFCL
leaderboard harness: the model is prompted to emit
`{"name":"...","arguments":{...}}` from the supplied JSON function specs.
The answer passes if one published possible-answer mapping matches the function
name, all expected parameters take an allowed value (empty-string entries in
the published ground truth mean the argument may be omitted), no unknown
argument is supplied, and the JSON is syntactically valid. Numeric comparisons
allow relative `1e-6`; strings are whitespace-stripped. Code is executed with
the published tests; math requires exact equality after Decimal parsing.
These details are fixed here before looking at any candidate answer.

## Primary endpoints and decision rule

The primary confirmatory analysis is run once, after all planned requests for
both arms complete. No interim quality analysis or optional stopping. Report
all outcomes including null/negative results.

**PPL primary effect:** `R = PPL_MXFP8 / PPL_NVFP4` (pooled over 8,192 paired
tokens), where `log R = mean_i(logprob_i(MXFP8) - logprob_i(NVFP4))`. Paired
two-sided 95% percentile interval from 20,000 bootstrap replicates resampling
128 consecutive 64-token blocks with replacement inside the paired dataset.
Point estimate `R_hat`; interval `[R_lo, R_hi]`.

**Tool-use primary effect:** task-clustered mean BFCL pass probability
`Δ_tool = mean_task(mean_3seeds pass_MXFP8 - mean_3seeds pass_NVFP4)`.
Two-sided 95% percentile interval from 20,000 bootstrap replicates resampling
the 400 tasks with replacement (all three seed outcomes for a sampled task).
This accounts for the three correlated samples per prompt. Six decimal places
are used for comparisons, not rounded report percentages.

**Predefined decision gates.**

1. **Superiority (switch to MXFP8):** switch the default only if
   `Δ_tool >= +0.020` (+2.0 percentage points) **and** its 95% interval lower
   bound is strictly above 0, **and** `R_hat <= 1.005` and `R_hi <= 1.010`
   (not more than 1% worse PPL at the upper confidence bound), **and** the
   general-task guard passes: on the combined 140 HumanEval+GSM8K task cluster
   mean, the MXFP8−NVFP4 point difference is no worse than −0.020 and its 95%
   interval lower bound is above −0.050.
2. **Non-inferiority without benefit (retain NVFP4):** if the superiority gate
   is not met, but `R_hi <= 1.010` and `Δ_tool` lower bound is above −0.020,
   report MXFP8 as not worse on these quality endpoints within the stated
   margins; retain NVFP4 as default because no benefit warrants the switch and
   it is the lower-memory head. This is a cost/default tie-break.
3. **Abort/harm:** if `R_hat > 1.010` or `R_lo > 1.0`, or the tool-use point
   estimate is worse by more than 2.0 pp, reject an MXFP8 default on quality
   grounds and retain NVFP4. If an interval is too wide to clear a gate, retain
   NVFP4 and report the result as inconclusive—not as equivalence.
4. **Data-integrity abort:** any missing PPL target, HTTP-failure rate >2% in
   either task arm, non-finite logprob, or a tokenizer/vocabulary mismatch
   aborts the analysis. Infrastructure retries use the same frozen request;
   no new prompts or seeds are substituted.

The code/math guard is deliberately separate from the tool-use claim: all
families and per-seed outcomes will be reported. Throughput/memory is
descriptive follow-up, not a hidden quality gate; a quality pass does not by
itself authorize changing the production default. The pre-existing NVFP4
default stays unless all intervention gates above pass and deployment checks
are subsequently satisfied.

## Analysis artifacts and deviations

Expected outputs: `ppl/ppl_dual-nvfp4-0036.json`,
`ppl/ppl_dual-mxfp8-head.json`, `tasks/confirmatory_tasks_dual-nvfp4-0036.json`,
`tasks/confirmatory_tasks_dual-mxfp8-head.json`, plus summary CSV/JSON and
`REPORT.md`. Any deviation from this frozen protocol will be listed with its
timestamp and reason; no threshold or seed changes after seeing data.
