# Dual-weight inference stack — validation run

Date: 2026-12-25 (Europe/Berlin). Hosts: luna (rank 0) + anna (rank 1), 2× NVIDIA DGX Spark GB10, TP=2 over the direct ConnectX-7 RoCE ring.

This is a measurement report, not a product claim. Every number below comes from files under this directory. `summary/*.csv` has all per-run rows; `summary/summary.json` has the machine-readable aggregates.

> **26.12.2026 follow-up:** [`experiments/quality_study/REPORT.md`](../quality_study/REPORT.md) adds the full-vocabulary KL and corpus PPL comparison that this run could not do. Against the official Mistral base it finds +3.00–4.09 % PPL and 0.143–0.173 nats mean symmetric KL for the NVFP4-Spark cores. This report's Q3 below is only the narrower `2310` vs `0036` comparison; its "small drift" reading must not be applied to official-base fidelity.

## Bottom line

| Q | Question | What the measurements say | Verdict |
| --- | --- | --- | --- |
| Q1 | Why does C1 vary 104–128 tok/s? | Same prompt/seed: 113.2–137.8 tok/s (mean 121.1, sd 7.1). Acceptance rate 52.3–67.3 %, accepted drafts per verify round 0.95–1.80. Throughput correlates with accepted drafts per round at r=0.93 (acceptance rate r=0.86). No throttle flags, no clock/power pattern, no thermal- or power-cap counter increments. However, the requested `temperature=0` was **clamped to 1.0** by this core, so this was *not* a greedy test. | **Confirmed for (a), refuted for (b), inconclusive for (c)** |
| Q2 | Does NVFP4 `lm_head` hurt MTP-3 acceptance? | Full dual NVFP4 head: 120.7 ± 5.7 tok/s, acceptance 0.584 ± 0.039. Dual + BF16 head: 103.5 ± 4.4 tok/s, acceptance 0.549 ± 0.047. Net gain for the NVFP4 head: **+16.6 %** (bootstrap 95 % CI for the difference 12.9–21.3 tok/s). Acceptance difference +3.5 pp (CI −0.2 to +6.9 pp) — no evidence of harm. | **Confirmed net win; acceptance effect inconclusive but not negative** |
| Q3 | Numerical drift: dual vs pure MXFP8 | 6 prompts × 64 teacher-forced positions. Top-1 agreement 93.75–100 %, top-5 overlap 92.2–95.3 %, top-20 KL proxy 0.0013–0.0177 nats (highest at 64k context). Reference-token PPL delta −3.0 % to +0.7 %. Measurable drift, but small on this slice. Full-vocabulary KL/PPL was **not** measurable with this API. | **Inconclusive for full-vocab KL; no noticeable divergence in measured top-20 / reference-token proxy** |
| Q4 | Where is the MXFP8 → NVFP4 concurrency crossover? | Dual-weight remains faster at every tested concurrency. Gain: C1 +20.4 %, C2 +11.0 %, C4 +11.2 %, C8 +5.9 %, C16 +5.9 %. Max allowed concurrency is 16. | **Refuted for c=1–16; crossover >16 or absent, not identifiable** |
| Q5 | Decode and MTP-3 acceptance vs context depth | 4k → 1M actual prompt tokens: TTFT 0.70 → 221.6 s (mean of two runs); steady decode 117.4 → 84.0 tok/s (−28.5 %); mean TPOT 8.58 → 11.96 ms. Acceptance varied 0.403–0.684 with no monotonic trend (means 0.559, 0.499, 0.527, 0.612, 0.595). 1M context used 7,818 KV pages = 1,000,704 tokens ≈ 3.0 GiB. | **Confirmed for context cost; MTP acceptance trend inconclusive (n=2 per depth)** |

## Method and protocol

* Validated model: `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` @ `1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465`; 2× GB10, TP=2, RoCE ring, 16 slots, MTP-3, 1,048,576-token context, prefill chunk 8,192.
* Source snapshots: Hyperflare core `434b732f30e3522d6c27b844be1b2cf6b7d83f1a`, recipes `9c9d48606eda60b89e3028c3be4ac2c8b91a5818`, three patches from this repo.
* Cores compared (luna/anna names):
  * **Pure MXFP8 (Q4 baseline):** `gb10-tp2-202612242310` on both hosts. It has the same NVFP4 target head, chunk 8,192 and MTP-3 as 0036, but only one MXFP8 weight set — no NVFP4 decode/verify copies.
  * **Dual weight:** luna `gb10-tp2-202612250036`, anna `gb10-tp2-202612250037`. Produced by the repository's Core 0036 export. This is the production core restored at the end of the run.
  * **Hybrid (Q2 only):** `gb10-tp2-202612251943` on both hosts. Built from the same sources with the target-head NVFP4 conversion disabled by an environment-gated experiment flag, so the `lm_head` stays BF16 (768 MiB per rank in the export inventory) while dense projections remain dual MXFP8/NVFP4. Patch: [patches/q2_hybrid_bf16_head.patch](patches/q2_hybrid_bf16_head.patch). Sources were restored (weights.py SHA-256 `d53057…`) after export. Its rank-1 slice on anna was staged by hard-linking the 40 unchanged files from 0037 and copying the six changed files (5.84 GiB); that slice is kept locally.
* All runs used the live OpenAI-compatible endpoint `http://100.64.0.7:8000`: max_tokens=512, `ignore_eos=true`, `stream=false`, fixed `seed=1234`, temperature requested as 0. Prefix cache was reset before every timed wave/run. All requests returned HTTP 200.
* Metric definitions: **wall tok/s** = completion tokens / client wall time for the request (Q1/Q2, as in the existing benchmark); **steady decode tok/s** = server `timings.predicted_per_second` (first-to-last token, Q5); **TPOT** = `timings.predicted_ms / (completion_tokens - 1)`; **acceptance** = `draft_n_accepted / draft_n`; **accepted/round** = accepted drafts / (completion_tokens − accepted drafts), equivalent to accepted drafts per verify round. Q1C additionally groups the API's per-token scheduler timestamps on a 1 ms gap; those groups equal `completion_tokens − draft_n_accepted` in 10/10 runs (a consistency check for the step count).
* Telemetry: 0.5 s sampler on both hosts (`scripts/telemetry_sampler.py`): nvidia-smi clocks/power/temperature/clock-event reasons and counters, `/proc/meminfo`, flare process RSS, all active RoCE port counters. Sampled window rows: `summary/telemetry_windows.csv`; raw JSONL (gzip): [telemetry/telemetry-luna.jsonl.gz](telemetry/telemetry-luna.jsonl.gz) and [telemetry/telemetry-anna.jsonl.gz](telemetry/telemetry-anna.jsonl.gz). Host telemetry was active for all Q1–Q4 and Q5 replicate 1, stopped before Q5 replicate 2 (see limitations).

### Required protocol deviation: the core cannot do greedy decoding

The test plan asked for `temperature=0, fixed seed`. On this serving core every distribution-sampling field is fixed at its default because `/v1/models` exposes `sampling_ranges` with all fields `null`: temperature 1.0, top_p 1.0, top_k −1, min_p 0.005. Explicit `temperature=0` is accepted but clamped to 1.0; the Prometheus counter `flare_sampling_parameter_clamped_total{parameter="temperature"}` increased by exactly 1 on each of the ten Q1A runs. The ten Q1A output hashes were all different, with the same prompt and seed. The engine documentation also explicitly rejects `temperature=0` as an internal condition; the HTTP layer silently clamps it.

**Consequence:** every Q1/Q2/Q4/Q5 generation below is temperature-1 sampled generation (seed request-controlled, not a bit-reproducible greedy replay). This is a real serving mode, but it is not the deterministic baseline requested. Q3 logprobs are raw full-vocab FP32 target logprobs before temperature/filtering, so Q3 is unaffected. The earlier repository benchmark calls that sent `temperature: 0` were also not greedy under this core — they should not be described as greedy until the sampling contract is fixed. This is the highest-priority finding for future benchmarking.

## Q1 — C1 variance (104–128 tok/s)

### Q1A — same prompt, ten consecutive runs

Ten runs, exact same prompt, seed 1234, max_tokens 512. No cache reuse between runs. Outputs were all different (10 unique hashes), consistent with the clamp finding.

| Metric | min | mean | max | spread |
| --- | ---: | ---: | ---: | ---: |
| wall tok/s | 113.24 | 121.14 (sd 7.13) | 137.80 | 21.7 % of min |
| acceptance rate | 0.5229 | 0.5732 (sd 0.0455) | 0.6728 | 28.7 % relative |
| accepted drafts / verify round | 0.947 | 1.286 (sd 0.254) | 1.798 | — |
| mean step interval (histogram), ms | 16.43 | 18.48 | 19.87 | — |

Pearson correlations with wall tok/s: acceptance rate **r=0.859**; accepted drafts per verify round **r=0.932**. Throughput is almost an identity in tokens-per-step / step-time (`tokens/step` vs `tok/s` r=0.93; step time itself varies from 16.4–19.9 ms). Slow runs do not have slow individual steps — they have more verify steps (fewer accepted draft tokens per round). All per-run rows: [summary/q1a.csv](summary/q1a.csv), raw [raw/q1a.json](raw/q1a.json).

### Q1B — three prompt buckets, 12 prompts, two rounds (24 runs)

Mean over the 8 runs per bucket:

| bucket | wall tok/s | acceptance | accepted/round | mean chosen surprisal (nats) | mean top-10 entropy (nats) | top-10 mass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code / boilerplate | 129.95 | 0.671 | 1.447 | 0.513 | 0.516 | 0.995 |
| standard prose | 110.17 | 0.539 | 0.957 | 0.596 | 0.582 | 0.990 |
| math / JSON (intended high-entropy) | 118.94 | 0.616 | 1.159 | 0.514 | 0.498 | 0.991 |

Across all 24 runs: tok/s vs acceptance r=0.86; acceptance vs top-10 entropy proxy r=−0.53; tok/s vs entropy r=−0.55. The "high-entropy" label was not empirically the highest-entropy bucket (math/JSON mean 0.498 versus prose 0.582); use the measured entropy, not the label. Acceptance remains the strongest correlate of throughput. Per-run: [summary/q1b.csv](summary/q1b.csv), raw [raw/q1b.json](raw/q1b.json), full top-logprob responses [raw/q1b-full-*.json](raw/).

### Q1C — step time and transport

Ten additional runs with `return_token_ids=true` and `return_token_timestamps=true`. Each speculative step is a microsecond-spaced cluster of token timestamps; step boundaries are >1 ms apart. Group count equals `completion_tokens − draft_n_accepted` exactly in 10/10 runs, validating the split.

* Per-run mean step gap: 16.43–21.29 ms.
* Pooled step-gap quantiles over 2,294 intervals: p50 **19.00 ms**, p95 **22.68 ms**, p99 **23.69 ms**, max **27.32 ms**.
* Per-run mean tokens/step: 1.89–2.77. Slower runs have more, shorter steps; the gap distribution stays in the same band. There is no 100 ms+ stall/outlier cluster.
* Telemetry over Q1A: clocks luna 2496–2505 MHz, anna 2528–2531 MHz; power mean ≈32 W, max 38.6 W; temperature max 53 °C; throttle bitmask `0x0` in every sample; SW-power-cap, HW-thermal, SW-thermal and HW-power-brake counters unchanged; `sw_power_cap` counter total unchanged over the whole 1.12 h session. No thermal/power throttling.
* RoCE telemetry over all Q1/Q2/Q4/Q5 windows: receive errors, link-down/recovery/symbol errors, constraint errors, discards and `port_xmit_wait` deltas were **all 0** (same for Q1C; the per-question totals are in `telemetry_windows.csv`). This is an indirect check only.
* **AllReduce latency is not exposed per collective/step by this engine build**; there is no allreduce histogram, and no per-step GPU event breakdown in the API. I therefore cannot compute real AllReduce p50/p95/p99 from this run. The token-timestamp step gaps include whatever collective waits occur, but they cannot be attributed to RoCE. That sub-question is inconclusive, not a guess.

**Q1 verdict:** the variance is dominated by MTP-3 acceptance / tokens per verify step. Under the actual fixed temperature-1 sampling contract, acceptance itself varies from run to run (same prompt and seed) because the sampling outcome differs. Thermal/power throttling is refuted as the cause. A direct RoCE contribution was not measured; no supporting errors or outlier step gaps were seen. With the core's current sampling contract there is no deterministic baseline that would remove the sampling-driven variance.

## Q2 — NVFP4 `lm_head`: acceptance and net gain

A/B on the same prompt, seed and request settings, 10 runs each (bf16 reference is the pre-2310 BF16 head; the two cores differ only in the target-head format; both keep NVFP4 dense decode copies). The full-dual numbers use a fresh ten-run series (`q2_full_0036`).

| Metric | Full dual (NVFP4 head, 0036) | Hybrid dual + BF16 head (1943) | Difference |
| --- | ---: | ---: | ---: |
| wall tok/s (mean ± sd) | 120.72 ± 5.74 | 103.52 ± 4.43 | **+16.6 %** (bootstrap 95 % CI +12.9 to +21.3 tok/s) |
| acceptance rate (mean ± sd) | 0.5839 ± 0.0392 | 0.5491 ± 0.0466 | +0.0349 (+3.5 pp; bootstrap CI −0.2 to +6.9 pp) |
| accepted drafts / verify round | 1.404 | 1.375 | +0.029 |
| mean step interval, ms | 19.50 | 22.44 | −2.94 ms |
| plan “loaded” memory, GiB | 36.39 / 36.52 (two restarts) | 36.07 | −0.32 to −0.45 GiB |
| KV pages in plan | 186,176 / 185,984 | 186,926 | +750 to +942 pages |
| export weight inventory | 30,172 MiB | 30,724 MiB | +552 MiB weights (768 MiB BF16 `lm_head` per rank) |

The NVFP4 target head is a clear net throughput win. It did **not** reduce acceptance in this sample; the point estimate is higher for the NVFP4 head, but the 95 % CI includes zero, so the acceptance difference is unresolved with n=10. Step time is 13 % lower with NVFP4. Mean step intervals are from the server's inter-token-latency histogram (sum/count); per-run values are in [summary/q2.csv](summary/q2.csv), raw in [raw/q2_full_0036.json](raw/q2_full_0036.json) and [raw/q2_hybrid_1943.json](raw/q2_hybrid_1943.json).

**Unexpected memory result:** weights grew by 552 MiB, yet the plan's “loaded” total is 0.32–0.45 GiB *lower* for the BF16-head hybrid and KV capacity is slightly higher. The export inventory shows the BF16 `lm_head` (768 MiB per rank) but 310 MiB lower fixed mappings overall (other allocations shrank more than the head grew). This is what the plan printed; it is not a model of expected byte counts and needs a repeat before treating it as a general memory effect. All per-rank memory details are in the service plan lines recorded in [manifest/plan_lines_tail.txt](manifest/plan_lines_tail.txt).

I tested BF16 as the “MXFP8/BF16” hybrid head because it is the pre-2310 reference format. The dual + MXFP8-head point is not covered by this run.

## Q3 — numerical drift vs pure MXFP8

**Update 26.12.:** The full-vocabulary comparison is now available against the official base in [`experiments/quality_study/REPORT.md`](../quality_study/REPORT.md). The Q3 results below remain a valid proxy comparison between the two Spark cores 2310 and 0036 only.

Setup: the pure-MXFP8 2310 core generated one fixed 128-token reference continuation per prompt (`thinking_token_budget=32`); both cores then teacher-forced the **same token IDs** via `/v1/completions`. For each of the first 64 continuation positions I captured (a) natural top-20 raw full-vocab logprobs and (b) the exact reference-token logprob (`logprob_token_ids` when the token was outside the natural top-20). Prompt tokens are real chat-template token IDs returned by the API. KL below is a **coarsened KL proxy**: on the token set common to both top-20 lists, with all remaining vocabulary mass collapsed to one OTHER class; it is not a full-vocab KL. PPL is the conditional perplexity of the fixed reference-token continuation, excluding positions whose logprob is exactly 0 (forced control tokens); it is not a general corpus PPL.

| prompt | class | prompt tokens | top-1 agree | top-5 overlap | top-5 exact | mean sym KL (nats) | PPL base → dual (Δ%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code_fib | code | 33 | 64/64 (100 %) | 0.953 | 0.766 | 0.00307 | 2.186 → 2.182 (−0.15 %) |
| json_user | structured JSON | 45 | 64/64 (100 %) | 0.950 | 0.813 | 0.00131 | 2.829 → 2.784 (−1.61 %) |
| reason_train | multi-step reasoning | 58 | 64/64 (100 %) | 0.922 | 0.672 | 0.00315 | 2.424 → 2.352 (−2.96 %) |
| reason_logic | multi-step reasoning | 45 | 60/64 (93.75 %) | 0.928 | 0.672 | 0.00945 | 2.180 → 2.188 (+0.39 %) |
| long_64k | long-context retrieval | 62,284 | 61/64 (95.3 %) | 0.931 | 0.688 | **0.01774** | 1.682 → 1.688 (+0.39 %) |
| long_256k | long-context retrieval | 249,524 | 63/64 (98.4 %) | 0.931 | 0.719 | 0.01394 | 2.131 → 2.146 (+0.71 %) |

Readings: top-1 agreement is 93.75–100 %, top-5 overlap 92.2–95.3 %, mean symmetric KL 0.0013–0.0177 nats. The largest mean drift is at 64k context (and 256k is second); the largest single-position KL is 0.292 nats at 256k, so there are individual tail positions with more drift. There is no prompt class where the surrogate shows gross divergence, but the long-context class is the one to re-check with full logits. The reference continuations were algorithmically generated and were not quality-reviewed answers; this is a drift probe, not an accuracy benchmark. PPL deltas are −3.0 % to +0.7 %.

**Limit:** real full-vocabulary KL and corpus PPL require prompt-logprobs or a logit dump. These cores were not exported with `--prompt-logprobs`; `/v1/completions` `echo` returns `400` (“prompt logprobs are not available in this model core”). The API also caps natural alternatives at 20, so `PPL` above is conditional on the chosen reference token and top-20 support is not the whole vocabulary. Treat Q3 as **inconclusive for the requested full-vocab metrics**, with a small-drift signal on the measured slice. Data: [summary/q3.csv](summary/q3.csv), raw [raw/q3_scores_2310.json](raw/q3_scores_2310.json), [raw/q3_scores_dual-0036.json](raw/q3_scores_dual-0036.json), reference [raw/q3_reference_2310.json](raw/q3_reference_2310.json).

## Q4 — concurrency crossover

Three rounds per concurrency for each core; the same prompts and seeds in both variants. Sum of 512-token completions / wave wall time. TPOT is the per-request mean `predicted_ms/(completion_tokens−1)`; p50/p95 are across all requests at that concurrency (3 rounds × c requests).

| c | Pure MXFP8 agg tok/s (sd) | Dual agg tok/s (sd) | Dual gain | Pure / dual per-request tok/s | Pure / dual TPOT p50–p95, ms | Pure / dual acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 103.9 (5.4) | 125.1 (1.8) | **+20.4 %** | 103.9 / 125.1 | 9.31–10.05 / 7.80–7.92 | 0.569 / 0.598 |
| 2 | 163.6 (6.0) | 181.6 (0.3) | **+11.0 %** | 83.4 / 91.8 | 11.56–12.51 / 10.61–10.84 | 0.583 / 0.552 |
| 4 | 245.6 (4.2) | 273.2 (7.3) | **+11.2 %** | 62.4 / 70.8 | 15.63–16.32 / 13.76–14.87 | 0.582 / 0.618 |
| 8 | 366.8 (9.3) | 388.6 (4.5) | **+5.9 %** | 47.4 / 50.3 | 20.13–21.31 / 18.87–19.81 | 0.563 / 0.588 |
| 16 | 522.3 (2.6) | 553.3 (0.6) | **+5.9 %** | 33.7 / 35.7 | 28.06–29.89 / 26.24–28.09 | 0.588 / 0.592 |

The dual-weight advantage shrinks from +20 % at C1 to about +6 % at the maximum allowed 16 slots, but never reverses. **No crossover exists in the tested range.** Going beyond c=16 requires a new export with a higher `--max-concurrency`; this run could not test it. The “average unique MoE experts activated per decode step” was not instrumented: this engine exposes no expert-activation counter/API, and I did not modify engine routing code. That sub-metric is unavailable, not estimated. All wave rows: [summary/q4.csv](summary/q4.csv); raw: [raw/q4_dual_0036.json](raw/q4_dual_0036.json), [raw/q4_mxfp8_2310.json](raw/q4_mxfp8_2310.json).

## Q5 — context-depth sweep (C=1)

Two independent runs per depth; actual prompt token count is from `usage`. TTFT is server `timings.prompt_ms`. Steady decode is `timings.predicted_per_second`; `wall tok/s including prefill` is in [summary/q5.csv](summary/q5.csv) and is not a steady-state metric. KV is the peak `flare_request_kv_pages` observed during the request (×128 tokens); the page-to-GiB conversion uses the plan's 0.3949 MiB/page. At 1M one extra `reserved` gauge also peaked at 7,813 pages; request+reserved peaked at 15,631 pages (~6.0 GiB) transiently, so do not add the two gauges as “live context”.

| actual prompt tokens | TTFT s (run 1 / 2) | steady decode tok/s (run 1 / 2) | acceptance (run 1 / 2) | KV request pages | KV GiB (approx) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,103 | 0.781 / 0.626 | 107.7 / 127.1 | 0.494 / 0.625 | 37 / 38 | 0.014 |
| 65,543 | 9.238 / 8.976 | 117.7 / 102.3 | 0.595 / 0.403 | 518 / 517 | 0.200 |
| 262,143 | 41.756 / 40.594 | 93.2 / 104.7 | 0.520 / 0.535 | 2,053 / 2,053 | 0.792 |
| 524,283 | 95.091 / 93.475 | 93.5 / 97.6 | 0.616 / 0.607 | 4,101 / 4,101 | 1.581 |
| 1,000,004 | 223.448 / 219.700 | 89.9 / 78.1 | 0.684 / 0.506 | 7,818 / 7,818 | 3.015 |

Mean steady decode: 117.4, 110.0, 99.0, 95.6, 84.0 tok/s; mean TTFT: 0.70, 9.11, 41.17, 94.28, 221.57 s; mean TPOT: 8.58, 9.14, 10.14, 10.47, 11.96 ms. Relative to 4k, the 1M mean is 28.5 % lower steady decode and 39.4 % higher TPOT. TTFT scales roughly with prompt length. Acceptance means across the five depths: 0.559, 0.499, 0.527, 0.612, 0.595 — no monotonic context trend; at 1M the two runs straddle (0.684 / 0.506). Context/decode cost is clear; an MTP-acceptance trend is not established with n=2.

The 4k, 64k, 256k, 512k and 1M targets were reached by iterating the filler count against `tokenize`; the pilot run that used naive division is preserved as `raw/q5.json` (actual prompt 952,384 for nominal 1M) and is not used for the table. The exact-depth runs are [raw/q5_exact.json](raw/q5_exact.json) and [raw/q5_exact_rep2.json](raw/q5_exact_rep2.json). Replicate 2 ran after host telemetry sampling was stopped; replicate 1 ran with it active. That is a small uncontrolled difference.

## Telemetry summary

All sampled windows had clock-event bitmask `0x0`; no SW-power-cap, HW-thermal, SW-thermal or HW-power-brake counter changed; no RoCE error/discard/link-recovery counter changed and `port_xmit_wait` delta was zero. Across 1.12 h of continuous sampling: clocks 2,431–2,548 MHz, GPU power max 66.1 W, temperature max 77 °C. At 1M context the clock means were lower (luna ≈2,445 MHz, anna ≈2,460 MHz in replicate 1) and temperature 77 °C, but no throttle flag or counter indicated throttling. Per-question host windows are in [summary/telemetry_windows.csv](summary/telemetry_windows.csv).

| Question | host-run windows | clock range (MHz) | power mean / max (W) | temp max (°C) | nonzero throttle/counter windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q1A | 20 | 2,496–2,548 | 32.4 / 38.6 | 53 | 0 |
| Q1B | 48 | 2,483–2,548 | 33.0 / 39.4 | 57 | 0 |
| Q1C | 20 | 2,483–2,528 | 33.1 / 39.5 | 60 | 0 |
| Q2 | 40 | 2,483–2,548 | 34.6 / 39.5 | 60 | 0 |
| Q4 | 60 | 2,483–2,528 | 35.2 / 46.2 | 62 | 0 |
| Q5 | 10 | 2,431–2,509 | 53.1 / 66.1 | 77 | 0 |

## Unexpected bottlenecks, failure modes and anomalies

1. **`temperature: 0` is silently clamped to 1.0** by this core (counter +1 per request). All ten same-prompt/seed outputs differed. The requested “deterministic baseline” does not exist through this API; sampling noise in MTP acceptance is therefore a confound for every Q1/Q2/Q4/Q5 comparison. Q3 raw logprobs are unaffected.
2. **Q2 memory is counter-intuitive:** BF16 target head adds 552 MiB of weight inventory but the plan's loaded memory is 0.32–0.45 GiB lower, with ~0.5 % more KV pages. BF16 likely removes some workspace (not isolated here), but the result needs confirmation.
3. **No full-vocabulary target-logit access:** prompt-logprobs graph absent, natural alternatives capped at 20. Q3 KL and PPL are proxies/conditional reference-token numbers, not the requested full-vocab KL/corpus PPL. Full-vocab would need a `--prompt-logprobs` export or an engine logit-dump path.
4. **No per-step AllReduce or MoE expert-count telemetry.** Q1C AllReduce attribution and Q4 expert fanout are therefore unavailable. Token timestamps give step-time quantiles but not transport decomposition.
5. **Q5 has only two replicates per depth and replicate 2 had host telemetry off.** Acceptance ranges overlap and are not enough to rank depths by acceptance. A single request is 512 tokens; this is not a long generation soak.
6. **Short Q3 references include reasoning and are truncated to 128 tokens with a 32-token thinking budget**; they contain some generation artifacts (repetition/self-correction). They are fixed likelihood slices, not a quality benchmark.
7. **Sampling/architecture caveats:** the engine's MoE routing reduction is documented as non-deterministic for prefill logprobs; repeated seeds are not bit-reproducible. The all-dense versus dual comparison in repo history is not re-run here.
8. **The maximum tested concurrency is 16** because that is the core's export limit. A crossover beyond it would require another export and possibly more memory per request; it is not inferable from this sweep.

## Top 3 engineering next steps (ranked)

1. **Make sampling deterministic or explicitly controllable.** Add declared sampling ranges (at minimum a supported `temperature` range including 0, or a special `top_k=1` greedy path) to the NemoChonk core; then rerun Q1A/Q4/Q5 in greedy mode. Impact: removes an uncontrolled 20 % C1 variance and makes every future A/B benchmark defensible. Acceptance: 10 identical requests produce identical token IDs at T=0 and the clamp counter stays 0.
2. **Add per-step transport + expert routing telemetry, and extend concurrency to find the real crossover.** Instrument AllReduce timing per step and unique MoE experts per decode step; export with `--max-concurrency` >16 and sweep 16/24/32 under the same fixed sampling mode. Impact: answers whether the remaining NVFP4 advantage is bandwidth- or compute-limited and gives a quantitative basis for slot sizing.
3. **Close Q3 with full-vocabulary logits and a held-out quality set.** Export both cores with `--prompt-logprobs` (or add a logit dump), run full-vocab KL/perplexity and a real code/JSON/math/long-context accuracy slice; include the dual + MXFP8-head point. Impact: turns the current small top-20 drift signal into a quality sign-off (or a real regression). The long-64k class and the 256k tail are the first places to look.

## Reproduce / files

* Harness: [scripts/validate_lib.py](scripts/validate_lib.py), [scripts/run_q1.py](scripts/run_q1.py), [scripts/run_q1c.py](scripts/run_q1c.py), [scripts/run_q2.py](scripts/run_q2.py), [scripts/collect_q3.py](scripts/collect_q3.py), [scripts/run_q4.py](scripts/run_q4.py), [scripts/run_q5.py](scripts/run_q5.py), [scripts/switch_core.py](scripts/switch_core.py), [scripts/export_hybrid.py](scripts/export_hybrid.py), [scripts/telemetry_sampler.py](scripts/telemetry_sampler.py), [scripts/analyze_results.py](scripts/analyze_results.py).
* Structured results: [summary/summary.json](summary/summary.json); per-run CSV: `q1a.csv`, `q1b.csv`, `q1c.csv`, `q2.csv`, `q3.csv`, `q4.csv`, `q5.csv`, `telemetry_windows.csv` under [summary/](summary/).
* Raw runs, API bodies, logs and switches: [raw/](raw/). Raw metric snapshots: [metrics/](metrics/) (gzip text). Compressed prompts: [outputs/](outputs/). Manifest, host facts, source commits, core inspect JSON: [manifest/](manifest/).
* State at end: original dual core restored on both hosts; luna ref `gb10-tp2-202612250036`, anna ref `gb10-tp2-202612250037`; `/health` 200; `weights.py` restored to SHA-256 `d53057…`; telemetry samplers stopped. Hybrid core 1943 remains cached for inspection; original repositories/sources otherwise untouched except this added experiments directory and the temporary core cache entries.
