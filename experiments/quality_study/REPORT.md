# NemoChonk quality study — official base vs NVFP4-Spark staged cores

Date: 2026-12-26. Follow-up to the 25.12. [validation run](../validation_run/REPORT.md).

**Erratum 2026-12-27:** core 2258 is the single-weight MXFP8-target-head stage, not a BF16-head core. The 26.12. version mislabeled it as BF16. The files/data are unchanged physically apart from renaming `single-bf16-2258` to `single-mxfp8-2258`; analysis text and labels are corrected. Core 1550 (BF16 head) was not part of that study.

This study adds important quality numbers and changes the earlier reading of Q3. It does **not** yet meet the full acceptance bar: see the strict-gap checklist below.

## Strict acceptance checklist

Assessed against the requirement: *full-vocabulary logits via a logit dump in the forward or engine instrumentation, held-out corpus PPL, multi-seed task evals, paired CIs with pre-defined abort margins, then a head decision.*

| Requirement | Status after this study | What is still missing |
| --- | --- | --- |
| Full-vocab logits via forward/engine logit dump | **Not met in the strict sense.** 24 complete 262,144-entry log-probability vectors were reconstructed via 2,048 `logprob_token_ids` chunks per position. Mathematically this is full-vocabulary log-softmax data plus an additive constant, with integrity checks against natural top-20 and sum-exp=1. It is still a request-path reconstruction, not an independent raw-logit dump added to the engine forward. | A dedicated raw-logit dump or engine hook, used as an independent cross-check of the reconstruction. |
| Held-out corpus PPL | **Method implemented on a fixed corpus, but small.** 2,048 tokens from WikiText-2, HumanEval canonical code, GSM8K worked answers and hand-authored JSON/tool schemas. Not self-generated targets. | Larger, documented held-out corpus and contamination/dedup audit; the JSON/tool portion is authored here, not an external held-out dataset. |
| Task evals across seeds | **Implemented with a power limit.** 82 prompts × 4 seeds per variant; T=1 sampling handled by independent repeats, not by fixing the sampler. Code and long-context are at ceiling. | Larger/harder benchmarks and more seeds. Tool-call deficits are only borderline and cannot support an equivalence or default-switch decision. |
| Staged attribution with paired CIs and pre-defined abort margins | **Paired CIs yes; pre-registration no.** Paired block-bootstrap CIs for PPL and position-bootstrap CIs for KL are recorded. No pass/fail margins or stopping rules were declared before the run; stage contrasts are descriptive/post-hoc. | A preregistered confirmatory run with pre-run success/abort margins and an independent sample. |
| Decide NVFP4 head vs MXFP8 for tool-heavy workloads | **Not decided.** No dual-weight core with an MXFP8 target head was built or measured. Existing contrasts are single-weight MXFP8 vs NVFP4 heads (2258 vs 2310) and dual BF16 vs NVFP4 heads (1943 vs 0036); no dual-weight MXFP8-head core exists. | Build and measure the dual NVFP4-Spark + MXFP8-head core on the same corpus/task suite. Keep the current NVFP4 head as the runtime default because no positive evidence justifies a switch, not because this study cleared it. |

The numeric results are real measurements and useful evidence, but until the gaps above are closed this is **not a complete acceptance-grade proof**, and it does not authorize a default-head switch.

## Verdict

The missing quality evidence is now measured, and it changes the earlier reading of Q3.

- **Against the official Mistral base checkpoint, all NVFP4-Spark-derived cores show a clear, measurable distribution shift.** Full-vocabulary symmetric KL at 24 fixed positions is **0.143–0.173 nats on average** (mean; median 0.027–0.040, maximum 1.93–2.23). Top-1 agreement with the reference is **87.5 % (21/24)**.
- **Corpus PPL on the same 2,048 target tokens is 3.421–3.457 vs 3.321 for the official base** — **+3.00 % to +4.09 %** relative PPL. Paired 64-token-block bootstrap 95 % intervals exclude zero for all four NVFP4-Spark-derived cores.
- **The dominant gap is introduced before the later head/dual optimizations.** The single-weight Spark core `2258` with MXFP8 dense weights and an MXFP8 target head already has the full gap (PPL +4.09 %, sym KL 0.173). Relative to it, the NVFP4 target head and the dual NVFP4 decode/verify weights change PPL by −0.14 % and −0.66 %; pairwise full-vocab KL among all Spark variants is only 0.0053–0.0150 nats, top-1 always agrees. The common factor is the NVFP4-Spark repack and dense re-quantization path, which precedes the measured optimizations.
- **Task results do not show a broad capability collapse.** Code and long-context retrieval are at ceiling (100 % for every variant), JSON/math are close to the reference, and the aggregate pass rate is 94.2–95.7 %. There is a borderline tool-call deficit for the single-weight MXFP8-head Spark core 2258 (85.0 % vs 90.0 %, −5.0 pp, task-block bootstrap CI −15.0 to 0.0 pp) and for dual-0036 (86.2 %, −3.8 pp, CI −11.2 to 0.0 pp). With 4 samples per 20 prompts and ceiling effects elsewhere, this suite is not powerful enough to declare equivalence or a broad quality regression.

**Bottom line:** the earlier Q3 statement "small drift" was true only for `2310 → 0036` (two Spark cores). It is **not** a statement about fidelity to the official model. Against the official checkpoint, the distribution shift and corpus PPL loss are real and larger. The Q2 quantization optimizations (NVFP4 target head, dual decode copies) are not where most of the gap appears in this study.

## What is the "official base" reference?

Reference: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) @ `001e8a39c5a0559a4da5683056bcc5547f0a2a18`, downloaded in full (59 GB). Its `params.json` declares FP8 E4M3 block weights (`qformat_weight=fp8_e4m3`, block 32, UE8M0 scales) and MXFP4 routed experts. **Mistral does not publish a BF16 master.** This is therefore the official published checkpoint, not an unquantized model. A community BF16 conversion exists on Hugging Face (~200 GB) but is neither official nor verified against the training master; it was not used.

The reference was exported and served with the same pinned Hyperflare build and recipe state, with no `dense_nvfp4` path. Two references were exported:

- `official-base-tp2`: `gb10-tp2-202612261451`; **used for the headline tables**. Reference service was `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
- `official-base-tp1`: `gb10-tp1-202612261340`; a single-GPU run used only as a parallelism control.

The official checkpoint's own quantization is part of the reference; the measured gap therefore combines (a) the third-party NVFP4-Spark conversion and (b) this recipe's NVFP4→BF16→MXFP8 repack. It does not compare to the pretraining BF16 master. The Spark variants were all measured as TP2 on the same two hosts. TP1-vs-TP2 control: PPL +0.59 %, sym KL 0.0187 nats, top-1 95.8 %. Parallelism contributes a small part; the bulk remains after controlling for it by using TP2 on both sides.

## Staged variants

| Label | Checkpoint | Dense prefill | Dense decode/verify | Target `lm_head` | TP | Role |
| --- | --- | --- | --- | --- | ---: | --- |
| `official-base-tp2` | official Mistral base | FP8 E4M3 block32 | FP8 E4M3 block32 | BF16 | 2 | **reference** |
| `official-base-tp1` | official Mistral base | FP8 E4M3 block32 | FP8 E4M3 block32 | BF16 | 1 | parallelism control |
| `single-mxfp8-2258` | NVFP4-Spark | one MXFP8 set | same MXFP8 set | MXFP8 | 2 | single-weight MXFP8-head stage (also includes the earlier MXFP8 target-head experiment) |
| `single-nvfp4-2310` | NVFP4-Spark | MXFP8 | same MXFP8 set | NVFP4 | 2 | isolates target-head conversion |
| `dual-bf16-1943` | NVFP4-Spark | MXFP8 | NVFP4 copies | BF16 | 2 | dual decode + BF16 head |
| `dual-0036` | NVFP4-Spark | MXFP8 | NVFP4 copies | NVFP4 | 2 | production core, 25.12. (luna 0036 / anna 0037) |

`2258` is the pre-2310 single-weight core with an MXFP8 target head; `2310` changes the single-weight target head to NVFP4; `0036` adds the dual NVFP4 dense decode/verify copies. `1943` is the laboratory BF16-head/dual core from the 25.12. study (its anna rank slice was hand-staged; provenance is flagged in the validation report). All are exported from the NVFP4-Spark checkpoint. Core inspect metadata is in `manifest/core_variants.json`; the official-base metadata is in `manifest/core_official-base-tp{1,2}_inspect.json`.

## What was measured

### Fixed token corpus

`data/ppl_windows.json` contains four windows, **128 context tokens + 512 scored target tokens each** (2,048 scored targets total). Every model sees exactly the same token IDs.

| Domain | Source | Window content |
| --- | --- | --- |
| `wiki` | WikiText-2 test via pinned `pytorch/examples` mirror `acc295dc…` | natural-language text |
| `code` | HumanEval tasks 100–107 (pinned `b9453e8f…`), prompt + canonical solution | Python |
| `math` | GSM8K test items 800–809 (pinned `3101c7d5…`), question + worked solution | arithmetic reasoning |
| `json_tool` | hand-authored tool schemas/calls, distinct from the task-eval cases | JSON/tool syntax |

Source files and their SHA-256 values are in `data/sources/` and recorded in `data/ppl_windows.json`. This is a deliberately small, fixed diagnostic slice, not a substitute for a standard held-out corpus. It has 2,048 tokens, not millions; per-domain results are single-window estimates.

### Corpus perplexity

`run_ppl.py` asks `/v1/completions` with the exact prompt token prefix, `max_tokens=1`, `logprobs=0` and `logprob_token_ids=[actual_next_token]`. The returned value is the raw target-token logprob. Prefix caching makes successive teacher-forced positions cheap. PPL = `exp(mean(-log p(target)))`; the target value is not sampled. All 2,048 positions produced a value for every variant. CIs resample 64-token blocks (5000 replicates); treat them as block-level uncertainty for this fixed slice.

### Full-vocabulary KL

The OpenAI-compatible API caps natural alternatives at top-20 and explicit-ID logprobs at 128 per request. A full distribution was reconstructed without approximation:

1. For 24 fixed positions (six per domain, target offsets 0/64/128/256/384/511 inside each 512-token target), send `max_tokens=1`, `logprobs=0`, `logprob_token_ids=[id range]` for all 2,048 chunks of 128 token IDs, covering **all 262,144 IDs**.
2. The first chunk warms the prefix cache; all later chunks shared the same cached prefix (`cache_hit_all_after_first=true`, cache length = full prefix). The target distribution is raw, before sampling filters.
3. Join chunks into a dense float32 log-probability vector. Raw `logsumexp(logprobs)` was within ±10⁻⁶ of 0 at every position/model. Independent check: top-20 IDs and values from the vector match a normal `logprobs=20` request exactly (float rounding ≤5×10⁻⁶); the vector sums to 1.000000005.
4. Compute KL over the full support, symmetric KL = 0.5·(KL(P_ref‖P_var) + KL(P_var‖P_ref)), JS, total variation, and top-1 agreement. The Q3-style proxy is reported too (union of both top-20 sets + one OTHER class, symmetric KL).

Each model has 24 × 262,144 = 6,291,456 stored logprobs in `kl/fullvocab_<variant>.npz` (float32, compressed) plus audit metadata in the sibling JSON. The measurement repeated on `dual-bf16-1943` gives mean symmetric KL **5.9×10⁻¹⁴** (max abs logprob difference 1.14×10⁻⁵, top-1 all equal), so numerical/capture noise is negligible.

### Task suite

`data/task_suite.json`: 82 prompts, **4 independent samples each** (seeds 4001–4004), **328 samples per variant**. All 1,968 requests returned HTTP 200 and stopped naturally (`finish_reason=stop`). Generation uses T=1.0; earlier validation showed this core's sampling ranges are null and `temperature=0` is silently clamped, so this is sampled generation, not greedy. Seeds differ but are not a determinism guarantee.

| Family | n prompts | Test |
| --- | ---: | --- |
| code | 24 | HumanEval tasks 0–23; generated function executed against the official test with 8 s timeout |
| math | 24 | GSM8K test 0–23; exact numeric final answer after `####`/boxed/last number |
| tool_call | 20 | hand-authored routing/argument prompts; exact parsed `{name, arguments}` equality with explicit JSON signatures/enums |
| json_schema | 8 | hand-authored extraction prompts; exact parsed object equality (numbers tolerant, booleans not) |
| long_context | 6 | synthetic retrieval at ~3,850 and ~15,790 text tokens, three needle positions; exact code answer |

Prompt envelopes: code 64, math 128, JSON/tool 32, long-context 32 thinking-token budget; max completion tokens 384/448/160/64 respectively. This suite is not a standardized leaderboard. Code and long-context are at ceiling and therefore insensitive to small differences; the hand-authored JSON/tool set measures strict format/argument behavior, not general tool-use competence.

## Results

### Corpus PPL (lower is better)

| Variant | wiki | code | math | json_tool | all (2048 tokens) | Change vs official TP2 (95 % block CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| official-base-tp2 | 15.553 | 1.478 | 2.689 | 1.968 | **3.321** | reference |
| official-base-tp1 | 15.801 | 1.486 | 2.685 | 1.976 | 3.340 | +0.59 % (+0.08 … +1.14 %) |
| single-mxfp8-2258 | 16.453 | 1.553 | 2.809 | 1.989 | 3.457 | **+4.09 %** (+1.95 … +6.37 %) |
| single-nvfp4-2310 | 16.586 | 1.539 | 2.801 | 1.985 | 3.452 | **+3.94 %** (+1.76 … +6.26 %) |
| dual-bf16-1943 | 16.035 | 1.551 | 2.769 | 1.988 | 3.421 | **+3.00 %** (+0.88 … +5.21 %) |
| dual-0036 | 16.295 | 1.553 | 2.771 | 1.971 | 3.429 | **+3.25 %** (+1.10 … +5.54 %) |

The difference is not confined to one domain: code and math are ~3–5 % higher relative PPL for all Spark variants; `json_tool` changes are under 1 % and their block CIs include zero. The TP1→TP2 effect is real but much smaller (+0.59 %; its CI excludes zero). Raw values and CIs: `summary/ppl.csv`, `summary/ppl_vs_official.csv`.

### Full-vocabulary KL against official-base-tp2 (nats per position)

| Variant | mean symmetric KL | 95 % position-bootstrap CI | median | max | top-1 agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| official-base-tp1 (TP control) | 0.0187 | 0.0026–0.0481 | 0.0022 | 0.340 | 95.8 % |
| single-mxfp8-2258 | **0.1729** | 0.0406–0.3590 | 0.0274 | 1.933 | 87.5 % |
| single-nvfp4-2310 | **0.1434** | 0.0358–0.3269 | 0.0302 | 2.027 | 87.5 % |
| dual-bf16-1943 | **0.1614** | 0.0420–0.3513 | 0.0397 | 2.072 | 87.5 % |
| dual-0036 | **0.1478** | 0.0324–0.3522 | 0.0336 | 2.233 | 87.5 % |

Mean forward KL (reference→variant) is 0.142–0.185 nats and mean reverse KL 0.144–0.161 nats; JS is 0.031–0.036 nats and total variation 0.117–0.131. Per-domain means show where the mean comes from:

- wiki: 0.052–0.054 nats; math: 0.032–0.068; json_tool: 0.043–0.049; **code: 0.427–0.526** for variants (TP control: 0.066).
- Medians are 0.027–0.040 nats. The mean is heavy-tailed: a few code-prefix branch points dominate. At the highest examples the reference puts ~0.64 probability on one token while the Spark core puts ~0.73 on a different token; e.g. a docstring-example continuation can flip between near-synonymous completions. Thus a high local KL does not by itself mean an incorrect program or answer. It does prove distributions are materially different.
- The union-top20+OTHER proxy gives 0.135–0.164 nats on these vectors (TP control 0.0176). The tail outside that union adds a modest remainder here, but the old 0.0013–0.0177 nats from Q3 is *not* comparable: it measured `2310 → 0036` only, not official→Spark.

Pairwise staged evidence (`summary/kl_pairwise_all.csv`): among the four NVFP4-Spark cores, mean symmetric KL is only **0.0053–0.0150 nats** and top-1 agrees at all 24 positions. `dual-0036` vs `dual-bf16-1943` (head conversion under dual) is 0.0095 nats mean, 0.0031 median; no top-1 disagreement. This is an order of magnitude below the ~0.15 nats gap to official.

### Staged PPL contrast (paired same tokens)

| Contrast | Mean NLL delta (to − from) | PPL change | 95 % block CI (NLL) |
| --- | ---: | ---: | ---: |
| official TP2 → official TP1 (TP control) | +0.00588 | +0.59 % | +0.00066 … +0.01131 |
| official TP2 → single-mxfp8-2258 (repack + dense re-quant) | +0.04012 | **+4.09 %** | +0.01884 … +0.06166 |
| 2258 → 2310 (single-weight target head MXFP8→NVFP4) | −0.00145 | −0.14 % | −0.00887 … +0.00634 |
| 2310 → 0036 (add dual NVFP4 decode) | −0.00665 | −0.66 % | −0.01277 … −0.00043 |
| 2258 → 1943 (confounded: single MXFP8 head → dual BF16 head) | −0.01057 | −1.05 % | −0.02000 … −0.00201 |
| 0036 → 1943 (NVFP4 head → BF16 head under dual) | −0.00247 | −0.25 % | −0.00993 … +0.00512 |

These contrasts are observational on one fixed corpus; the head/dual deltas are small and some CIs exclude zero. They suggest the later optimizations do not add PPL damage relative to the Spark single-weight stage; they do **not** show these optimizations close the gap to official. The breakdown cannot separate the third-party NVFP4-Spark repack from the local NVFP4→BF16→MXFP8 repack without an intermediate core built from the official checkpoint.

### Task pass counts (4 samples each)

| Variant | code | math | tool_call | json_schema | long_context | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| official-base-tp2 (ref) | 96/96 | 91/96 | 72/80 | 30/32 | 24/24 | 313/328 (95.4 %) |
| official-base-tp1 | 96/96 | 92/96 | 71/80 | 31/32 | 24/24 | 314/328 (95.7 %) |
| single-mxfp8-2258 | 96/96 | 90/96 | 68/80 | 31/32 | 24/24 | 309/328 (94.2 %) |
| single-nvfp4-2310 | 96/96 | 93/96 | 70/80 | 31/32 | 24/24 | 314/328 (95.7 %) |
| dual-bf16-1943 | 96/96 | 92/96 | 70/80 | 31/32 | 24/24 | 313/328 (95.4 %) |
| dual-0036 | 96/96 | 89/96 | 69/80 | 32/32 | 24/24 | 310/328 (94.5 %) |

Task-block bootstrap (resampling prompts, not responses) for the quantized variants vs official TP2: code and long-context differences are 0 because both are at 100 %. Math is −2.1…+2.1 pp; JSON is +3.1…+6.2 pp with small n and CIs touching zero; tool_call is **−5.0 pp** for 2258 (CI −15.0…0.0) and **−3.8 pp** for 0036 (CI −11.2…0.0); the other tool-call point estimates are −2.5 pp. These are at best borderline signals, not established regressions; the ceiling and N make this suite insensitive. In particular, passing 24 easy HumanEval tasks and six short retrieval prompts does **not** rule out damage on realistic long-horizon coding/tool workloads. Detailed rates and CIs are in `summary/tasks.csv` and `summary/tasks_vs_official.csv`.

## Reliability, limitations and what this does not prove

- **Reference is the official FP8/MXFP4 checkpoint, not BF16.** The true "unquantized original" is not published; conclusions compare to the publisher's released base, which is the strongest public reference available here.
- **Small selected slices.** 2,048 PPL tokens and 24 full-vocab positions; six per domain. Positions are deterministic offsets, not a random benchmark sample. The KL mean is heavy-tailed; report both mean and median. Confidence intervals are bootstrap over positions/blocks and capture slice uncertainty only.
- **The TP1 control has a measurable difference.** All headline variant comparisons use TP2 on both sides. The TP control quantifies residual architecture/parallelism sensitivity (0.0187 nats mean, PPL +0.59 %); it is smaller than the quantized gap but not zero.
- **Official TP1/TP2 and all quantized variants were loaded sequentially through the same Hyperflare build and recipe state.** Not a vendor vLLM evaluation and not a consumer-workload benchmark.
- **Sampling is not deterministic.** `temperature=0` is clamped to 1.0 by this core (validation run, 25.12.). Task results are T=1 draws from seeds 4001–4004; repeats are independent draws, not deterministic pairs. Ties in pass/fail arise from sampling. The PPL and KL metrics use raw target logprobs, unaffected by sampling filters.
- **Task suite is small, partly hand-authored and at ceiling for code/long-context.** It does not cover real agent traces, repository-level SWE, tool-call schemas beyond 20 prompts, or security-sensitive outputs. The tool-call signal merits replication on a larger established benchmark before decisions.
- **No BF16 master comparison.** The gap from official base includes the publisher's own FP8/MXFP4 quantization; it is not a measure of "loss vs full precision training".
- **No long-context 64k/256k full-vocabulary KL in this study** (the previous Q3 had six top-20 slices up to 256k; the new full-vocab assay uses short 128–639-token prefixes). Long-context quality against the official model remains under-sampled.
- **The staged design cannot isolate the third-party repack from the local dense re-quantization.** `single-mxfp8-2258` is already after NVFP4-Spark. The measured gap belongs to that prefix path; attributing it further needs an official-base core with only one extra step.

## Reproduction and artifacts

- Main files: [quality_summary.json](summary/quality_summary.json), [ppl.csv](summary/ppl.csv), [ppl_vs_official.csv](summary/ppl_vs_official.csv), [stage_ppl_effects.csv](summary/stage_ppl_effects.csv), [kl_pairwise.csv](summary/kl_pairwise.csv), [kl_pairwise_all.csv](summary/kl_pairwise_all.csv), [tasks.csv](summary/tasks.csv), [tasks_vs_official.csv](summary/tasks_vs_official.csv), [repeat_noise.json](summary/repeat_noise.json).
- Scripts: [quality_lib.py](scripts/quality_lib.py), [build_corpora.py](scripts/build_corpora.py), [run_ppl.py](scripts/run_ppl.py), [run_fullvocab.py](scripts/run_fullvocab.py), [run_tasks.py](scripts/run_tasks.py), [analyze_quality.py](scripts/analyze_quality.py).
- Raw: `ppl/ppl_<variant>.json`, `kl/fullvocab_<variant>.{npz,json}` (24 × 262,144 float32 logprobs each plus audit metadata), `tasks/tasks_<variant>.json` (all 328 responses per variant), `logs/` (run/export/serve logs), `manifest/`.
- Build corpus with the serving tokenizer available: `python3 scripts/build_corpora.py`. Then per active core:

```bash
cd experiments/quality_study/scripts
python3 run_ppl.py --variant <label>
python3 run_fullvocab.py --variant <label>      # 2048 requests per position; prefix cached
python3 run_tasks.py --variant <label> --samples 4
python3 analyze_quality.py
```

The source files are committed under `data/sources/`. The vendor switches used the validation runner's `switch_core.py`; official-base serving and export logs are in `logs/`, with the exact core paths in `manifest/`.

### Host and provenance notes

- Official base: downloaded to luna (59 GB), config shim `{"architectures":["NemoChonkForConditionalGeneration"]}`, exported TP1 (`gb10-tp1-202612261340`) and TP2 (`gb10-tp2-202612261451`). The TP2 rank-1 slice was distributed by Flare to anna as `gb10-tp2-202612261455`; an initial explicit-core invocation failed its filename check, and starting anna without a core argument (matching the production unit) succeeded. The measured official HTTPS endpoint reported `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
- To make room for the 59 GB official checkpoint on anna, experimental NVFP4-Spark cores (`2258`, `2310`, `1943` and older caches) and the anna NVFP4-Spark checkpoint were deleted; production `gb10-tp2-202612250037` was kept. After the study the anna official TP2 slice and checkpoint were removed again. Luna retains the official TP1/TP2 cores and the official checkpoint; luna also retains the other TP2 Spark cores with both rank slices, from which an anna slice can be re-distributed if a rerun is needed.
- The 26.12. run temporarily used a dedicated SSD key for the direct luna→anna checkpoint copy (the copy reached ~434 MB/s, vs slow HF download to anna); the key line was removed from anna's `authorized_keys`, the private key was deleted from luna, and the temporary unit/logins were closed. No raw credentials are in the repo.
- **Restored state (26.12. after the study):** production refs `gb10-tp2-202612250036` on luna / `gb10-tp2-202612250037` on anna; both services active; `/health` 200; model ID `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`. Final state is in [manifest/final_state.json](manifest/final_state.json). Telemetry samplers from 25.12. were not restarted.
- The validation run's original Q3 remains a correct report of its own narrower comparison; this report supersedes its "small drift" interpretation for absolute quality. Q2's throughput conclusion is untouched.

## What I would do next

1. **Trace the gap to the NVFP4-Spark conversion before changing the serving recipe.** Export/compare the official base with intermediate precision states (official FP8 → third-party NVFP4 prefill weights → local MXFP8 repack) and include the publisher's authoritative artifacts/hashes. If the third-party repack is already responsible, the fix is a new checkpoint or a reference-guided repair, not more serving tuning.
2. **Run a larger, harder task suite on the official reference and the two relevant endpoints.** Use an established benchmark such as full HumanEval/MBPP plus a real tool-call dataset and a repository-level coding task, with more samples per task and pre-registered pass@k. Resolve the tool-call signal and confirm whether the measured distribution shift reaches user-visible failures.
3. **Resolve the head trade-off on the current core and extend the full-vocab study.** Build the dual NVFP4-Spark + MXFP8 target-head core that was not measured here (and, if useful, a BF16 target-head core) with the same TP2 setup; compare full-vocab KL, corpus PPL, strict tool/code evals and throughput. Increase the full-vocab position count and add 64k/256k contexts. Keep quality-gated defaults for tool-heavy workloads until that data exists.
