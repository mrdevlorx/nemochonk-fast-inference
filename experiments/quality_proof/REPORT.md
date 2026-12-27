# NemoChonk strict quality proof — preregistered NVFP4 vs MXFP8 target-head decision

Date: 2026-12-27. Follow-up to the 26.12. [quality study](../quality_study/REPORT.md).

## Decision

**Retain the NVFP4 target `lm_head` as the production default.** Under the
protocol frozen in [prereg/confirmatory.md](prereg/confirmatory.md) before any
confirmatory request, the dual-weight NVFP4-Spark core with an MXFP8 target head
**passed the non-inferiority gates but failed the superiority gate**:

| Frozen endpoint | NVFP4 head (0036) | MXFP8 head (270540) | MXFP8 − NVFP4 | 95 % paired interval | Result |
| --- | ---: | ---: | ---: | --- | --- |
| Pooled held-out PPL, 8,192 tokens | 3.473870 | 3.460273 | ratio **0.996086** | 0.990965 … 1.001191 | passes non-inferiority, no superiority |
| BFCL-simple tool success (400 tasks × 3 seeds) | 92.333 % | 92.167 % | **−0.167 pp** | −1.250 … +0.833 pp | fails +2.0 pp superiority gate; passes −2.0 pp non-inferiority margin |
| General guard: HumanEval + GSM8K (140 tasks × 3 seeds) | — | — | **−0.476 pp** | −1.429 … +0.476 pp | guard passes (not worse than −2.0 pp point / −5.0 pp lower bound) |

The PPL point estimate is slightly favorable to MXFP8, but its interval includes
1.0 and the tool-use improvement is far below the predeclared +2.0 pp threshold.
There is no evidence for switching. NVFP4 is retained as the lower-byte head;
no head or production core was changed.

## What this closes — and what it does not

| Original strict gap | Status after this run | Remaining limit |
| --- | --- | --- |
| Real engine-level full-vocabulary logits dump, not only API logprobs | **Implemented and captured.** 24 prompts × 262,144 raw logits each for official base, NVFP4-head and MXFP8-head Spark. See “Engine-level raw logits”. | Diagnostic single-host graph-replay path, not the production TP2 process; 20 of 24 prompts used only the final 128-token context. Exploratory only. |
| Larger held-out PPL | **Done.** Independent 8,192-token corpus (4× prior 2,048), four external domains, two head arms plus official TP1 reference. | Single fixed slice per domain; no contamination audit; not a substitute for a broad model-quality benchmark. |
| Multi-seed task eval | **Done.** 400 BFCL-simple, 40 held-out HumanEval and 100 held-out GSM8K items × 3 seeds = 1,620 generations per arm; same bank on official TP1. | BFCL uses a local frozen JSON-call protocol, not the official leaderboard harness. Accuracy is high on math/code; subtle harm may remain undetected. |
| Pre-defined success/abort margins with paired CIs | **Done.** Thresholds, seeds, corpora, scorer and stopping rule frozen before candidate answers; one final analysis, no optional stopping. | Paired intervals condition on the chosen prompts/windows. Exploratory reference contrasts are labelled separately. |
| Build and decide dual NVFP4-Spark + MXFP8 target head | **Done.** Dual-weight MXFP8-head core exported as luna `gb10-tp2-202612270540` / anna `gb10-tp2-202612270543`; measured against production dual NVFP4-head `0036/0037`. | No MXFP8-head throughput benchmark was run; the quality result does not justify spending on one now. |

**This is not product sign-off against the official model.** The larger corpus
confirms a persistent gap: both Spark heads are **4.8–5.2 % worse PPL** than the
official TP1 base. The gap is a quality risk that the head choice does not fix.
The original study's attribution and its erratum must be read together: core
2258 was an **MXFP8**-target-head stage (not BF16); the corrected old artifacts
are in commit `ad180dd`. The prior "head-only BF16→NVFP4" labels were wrong and
have been corrected; the dual BF16-head contrast 1943 remains separate.

## Confirmatory design

The preregistration was committed as `fbd6fb0` before the first PPL/task request.
It fixed the two arms, sources/slices, tokenization, three seeds, prompt
envelopes, BFCL scorer, PPL computation, 20,000-replicate paired bootstrap
intervals, and switch/retain/abort gates. Full wording and hashes are in
[prereg/confirmatory.md](prereg/confirmatory.md).

- **Arms:** `dual-nvfp4-0036` (current default) versus `dual-mxfp8-head`. The
  only recipe difference is `NEMOCHONK_TARGET_HEAD_MXFP8=1`, which selects
  `mxfp8_draft_head` instead of `nvfp4_draft_head` in
  `hyperflare_recipes/recipes/mistral5/weights.py`. Dense weights, MTP draft
  head, graph configuration and TP2 layout are unchanged. The experiment flag
  was restored to the original file after export.
- **PPL corpus:** 16 disjoint windows, four per domain, 128 context + 512
  scored tokens = **8,192 scored tokens**. Domains: WikiText-2 test chars
  `[12000,50000)`; HumanEval tasks 024–079 prompt+canonical solution; GSM8K
  items 024–223 question+worked answer; BFCL v3 multiple items 0–79
  question+reference. No source slice overlaps the prior 26.12. study's PPL
  slices.
- **Task bank:** all 400 BFCL v3 simple questions with possible answers,
  HumanEval tasks 024–063, GSM8K items 024–123; seeds 7301/7302/7303 at
  temperature 1.0. Thinking budgets and output limits are frozen in the runner.
- **Scoring:** BFCL is a local single-call JSON protocol over the public
  questions. A response passes when the function name, expected parameters and
  allowed values match one published possible-answer mapping, optional
  arguments are handled, unknown keys fail, and JSON parses. This is **not** the
  official BFCL grading harness. Code runs the published tests; math uses exact
  Decimal equality.
- **Integrity:** all 1,620 candidate responses, all 1,620 baseline responses and
  all 1,620 official-reference responses were HTTP 200; all 8,192 PPL targets
  per arm were finite and present. No seed or source was replaced.

## Primary PPL result

Per-target log probabilities were obtained from `/v1/completions` with exact
prompt token IDs and `logprob_token_ids=[target]` (teacher forcing; no sampling
distribution used), resetting the prefix cache before each primary-arm window.
The ratio is `PPL(MXFP8)/PPL(NVFP4)`. The interval resamples the 128 paired
64-token blocks 20,000 times.

| Variant | Mean NLL | PPL | Relative PPL vs NVFP4 |
| --- | ---: | ---: | ---: |
| dual-nvfp4-0036 (current default) | 1.245269 | 3.473870 | 1.000000 |
| dual-mxfp8-head (candidate) | 1.241347 | 3.460273 | **0.996086** |
| official-base-tp1 (external reference) | 1.194577 | 3.302160 | 0.950466 |

Mean NLL difference MXFP8 − NVFP4: −0.0039216, block-bootstrap 95 % CI
−0.0090760 … +0.0011908. PPL-ratio CI: **0.990965 … 1.001191**.

### By domain

| Domain | Tokens | NVFP4 PPL | MXFP8 PPL | MXFP8/NVFP4 | Official TP1 PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| WikiText-2 (disjoint later slice) | 2,048 | 24.3988 | 24.1554 | 0.9900 | 22.4632 |
| HumanEval code | 2,048 | 1.5301 | 1.5352 | 1.0033 | 1.4522 |
| GSM8K math | 2,048 | 1.6001 | 1.6010 | 1.0005 | 1.5401 |
| BFCL multiple tool text | 2,048 | 2.4379 | 2.4148 | 0.9905 | 2.3667 |

### External official reference

The official TP1 control was run on the same 8,192-token corpus; it is not one
of the two preregistered head arms. Its PPL is **3.302160**. Both Spark heads
remain clearly worse:

- NVFP4 head / official: **1.051999**, block-bootstrap 95 % CI 1.040086 … 1.064254.
- MXFP8 head / official: **1.047882**, 95 % CI 1.034977 … 1.061219.

The prior smaller study found +3.00–4.09 % for the staged Spark cores against
official TP2. On this larger independent corpus the two current arms are
**+5.20 % and +4.79 % vs official TP1**. The earlier TP1-vs-TP2 control was
+0.59 % PPL, so TP1 is not hiding a favorable official result. The persistent
gap is larger than the head difference; this run does not close it.

## Confirmatory task results

Each cell is pass rate over 3 seeds per task. Intervals are paired task-cluster
bootstrap 95 % intervals (20,000 replicates). Reference contrasts against
official TP1 are exploratory, not part of the switch rule.

| Family | Tasks × seeds | Official TP1 | NVFP4 head | MXFP8 head | MXFP8 − NVFP4 | MXFP8 − official TP1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BFCL-simple tool calls | 400 × 3 | 92.083 % | 92.333 % | 92.167 % | −0.167 pp [−1.250, +0.833] | +0.083 pp [−1.000, +1.250] |
| HumanEval code (execution tests) | 40 × 3 | 97.500 % | 97.500 % | 98.333 % | +0.833 pp [0.000, +2.500] | +0.833 pp [0.000, +2.500] |
| GSM8K math (numeric exact) | 100 × 3 | 96.667 % | 97.000 % | 96.000 % | −1.000 pp [−2.333, 0.000] | −0.667 pp [−1.667, 0.000] |

BFCL task-level paired wins/losses/ties: **12 / 13 / 375** (MXFP8 vs
NVFP4; 375 of 400 prompts have identical pass probability across seeds).
The preregistered superiority gate required at least +2.0 pp with a lower
interval bound above zero; the observed −0.167 pp cannot pass. The guard on the
140 code/math tasks is −0.476 pp [−1.429, +0.476 pp] and passes.

For context, on the official TP1 reference the same bank gives 93.333 % of all
1,620 generations; NVFP4-head gives 93.580 % and MXFP8-head 93.333 %. Task-mean
contrasts vs official are +0.247 pp [−0.741, +1.235] for NVFP4 and 0.000 pp
[−0.864, +0.864] for MXFP8 (equal weighting over the 540 tasks). On this harder
external tool bank the earlier small hand-authored tool deficit does not
reproduce: absolute BFCL difference vs official is +0.25 pp, CI including zero.
This does not erase the PPL gap above.

## Engine-level raw logits

The prior study's full-vocabulary vectors were API reconstructions from 2,048
`logprob_token_ids` chunks per position. This run additionally captured real
engine tensors, 24 fixed prefixes each for:

1. official base,
2. NVFP4-Spark dual with NVFP4 target head,
3. NVFP4-Spark dual with MXFP8 target head.

Method: a diagnostic `ignition debug-serve` on one GB10 loaded the model and ran
the actual `prefill128` graph, then read `PreparedMistral5Decoder.scratch.logits`
after graph replay. The dumped tensor is the raw pre-log-softmax vocabulary
vector, shape **1 × 262,144**, float32, before the API's logprob extraction. The
server was graph replay, not eager Python and not production TP2 serving.
Instrumentation patches are archived in [patches/](patches/); the executor read
point is the capture actually used, while the earlier forward hook was not
needed. The full logs and raw `.npz` files are in [raw/rawlogits/](raw/rawlogits/)
and [logs/](logs/).

Integrity: all 72 tensors finite and shape 1×262,144; normalized probabilities
sum to 1 within relative absolute error **8.9×10⁻¹⁶** in float64; predicted
top-1 IDs agree with the corresponding API vector at all four positions where
contexts match exactly.

| Raw-logit contrast (24 matched 128-token prompts) | Mean symmetric KL | Median | Max | Top-1 agreement |
| --- | ---: | ---: | ---: | ---: |
| Official vs NVFP4-head Spark | 0.089653 | 0.037690 | 0.822048 | 23 / 24 |
| NVFP4-head vs MXFP8-head Spark | **0.016275** | 0.006699 | 0.149778 | 24 / 24 |

The two heads are much closer to each other than either is to official, consistent
with the PPL contrast. These raw logits are exploratory and did not enter the
predeclared decision rule or its intervals.

**Cross-check and scope caveat:** the 24 raw prompts used the last 128 token IDs
of each fixed position prefix. The four `p000` positions have a full 128-token
prefix; on those exact contexts, raw official vs prior API official-TP1 mean
symmetric KL is **0.007351** (top-1 4/4), and raw Spark single-host vs prior API
dual0036 TP2 is **0.011266** (top-1 4/4). The remaining 20 prompts have a
shortened suffix context and are compared only raw-to-raw on the same suffix;
they are not compared to prior full-prefix API vectors. This is independent
evidence that a real engine tensor is accessible, but it is not a raw TP2
replica of every confirmatory measurement. See
[summary/raw_logits_validation.json](summary/raw_logits_validation.json).

## Limits, deviations and operational state

- **PPL is the quality warning sign.** The new independent corpus makes the
  official gap more convincing (5.2 % vs old 3.25 % for production), not smaller.
  The head decision is only “do not switch target head”; it does not validate
  the quantized stack as equivalent to official.
- **No official BF16 master exists.** Reference is the official FP8/MXFP4
  checkpoint, already quantized. The local checkpoint is a third-party
  NVFP4-Spark repack; this study does not isolate repack from local re-quant.
- **Task power and protocol.** 400 BFCL simple prompts are easier than full
  BFCL/agent workloads; code/math are high accuracy and at ceiling-like levels.
  BFCL scoring is local, not the official harness. T=1 sampling is nondeterministic
  (the core clamps temperature 0 to 1); three fixed seeds estimate average
  sampled success, not deterministic greedy quality. Code/math CIs can include
  zero or reach a boundary with these sample sizes.
- **Raw dump is diagnostic, not production.** It is single-host TP1-like graph
  replay, only 24 short contexts, and 20 use suffix context. No raw TP2 dump or
  all 8,192 token positions were captured. The primary intervals therefore still
  rest on API-faithful target logprobs; raw tensors independently validate that
  path on four exact contexts.
- **Deviations:** the external official TP1 reference PPL was initially run
  sequentially and then rerun with 16 independent windows on one fresh cache,
  using the identical per-target requests; this reference is not one of the two
  primary arms. The primary arms kept the frozen sequential reset-per-window
  protocol. The analysis implementation initially inverted the PPL ratio sign
  and grouped domain rows by local window index; both were corrected before
  publication, all raw values and thresholds were unchanged, and the decision
  is identical. See [prereg/deviations.md](prereg/deviations.md).
- **State restored:** production refs remain
  `gb10-tp2-202612250036` (luna) / `gb10-tp2-202612250037` (anna), both services
  active, `/health` 200, model ID
  `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`. Candidate core
  `202612270540` / `202612270543` remains in cache for reanalysis. Official
  luna ref restored to prior TP2 `202612261451`; temporary diagnostic/service
  units stopped; recipe debug flag restored. No production core was switched.

## Artifacts

- [prereg/confirmatory.md](prereg/confirmatory.md): frozen hypotheses, thresholds,
  data/script hashes and stopping rule.
- [summary/confirmatory_summary.json](summary/confirmatory_summary.json): primary
  decision, paired intervals and gate evaluation.
- [summary/confirmatory_ppl.csv](summary/confirmatory_ppl.csv),
  [summary/confirmatory_ppl_domains.csv](summary/confirmatory_ppl_domains.csv),
  [summary/confirmatory_tasks_families.csv](summary/confirmatory_tasks_families.csv),
  [summary/confirm_tasks_per_task.csv](summary/confirm_tasks_per_task.csv).
- [summary/reference_summary.json](summary/reference_summary.json) and
  `summary/confirmatory_*_with_reference.csv`: official TP1 reference and
  exploratory contrasts.
- [summary/raw_logits_validation.json](summary/raw_logits_validation.json),
  `summary/raw_logits_pairwise.csv`, `summary/raw_logits_api_crosscheck.csv`:
  raw-tensor integrity, paired KL, and API cross-check.
- [ppl/](ppl/), [tasks/](tasks/): complete raw per-token logprobs and per-request
  responses/evals for all three variants.
- [data/](data/): frozen source snapshots, exact tokens, task bank and hashes.
- [manifest/](manifest/): inspected core metadata for the three variants.
- [scripts/](scripts/): corpus builder, primary runners, analysis scripts,
  reference runner and raw-logit analyzer.

Production stays on NVFP4. Any future switch requires new predeclared evidence,
not reinterpretation of these exploratory findings.
