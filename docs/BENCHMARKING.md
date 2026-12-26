# Benchmarking

All numbers here are **own measurements** on the two DGX Spark nodes (luna + anna, TP=2) from 24./25.12.2026. They are not vendor benchmarks. Prompt lengths below are the actual token counts; the nominal targets are slightly larger.

**Sampling caveat (25.12.2026).** Requests contain `temperature: 0`, but this core's `/v1/models` exposes no sampling ranges and its fixed default is `1.0`. The value is silently clamped (the `flare_sampling_parameter_clamped_total{parameter="temperature"}` counter increments). Ten same-prompt, same-seed runs produced ten different outputs. The timing rows in this file are therefore **temperature-1 sampled generation, not greedy decoding**. See [`experiments/validation_run/REPORT.md`](../experiments/validation_run/REPORT.md).

## Harness

`scripts/nemochonk_bench.py` drives the OpenAI-compatible endpoint. It does a warmup, resets the prefix cache, then:

- **Decode:** for each concurrency C in 1,2,4,8,16, starts C simultaneous `/v1/chat/completions` requests at a barrier. Each request has a fixed ~60-token prompt with unique lane/round labels (prevents prefix-cache reuse), `max_tokens=512`, `temperature=0` (sent; clamped to 1.0 as noted above), `ignore_eos=true`, `stream=false`. The standard full run uses **2 rounds**; C1 comparisons used 4 rounds per series.
- **Prefill:** one request per nominal size (1k, 8k, 32k, 131k, 262k, 524k, 1M) with `max_tokens=64`, after `/v1/cache/reset`; the actual prompt is sized using `/v1/tokenize`. Each prefill is one request in the full run. The final JSON confirms `cache_n = 0` for all seven points.

Run command:

```bash
python3 scripts/nemochonk_bench.py \
  --base http://100.64.0.7:8000 \
  --model elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark \
  --out benchmark/final-dual-nvfp4.json \
  --mode all --concurrencies 1,2,4,8,16 \
  --decode-rounds 2 --decode-tokens 512 \
  --prefill-targets 1024,8192,32768,131072,262144,524288,1000000 \
  --prefill-tokens 64
```

### What the numbers mean

| Metric | Definition |
| --- | --- |
| **walls tok/s** | total `usage.completion_tokens` across a decode wave / wall time in seconds. Includes the 60-token prompt and HTTP overhead. This is the primary comparison and what the poster displays. |
| **server predicted tok/s** | mean of per-request `timings.predicted_per_second` (decode only, no prompt/HTTP). Useful as a cross-check, not the poster metric. |
| **prompt tok/s** | `timings.prompt_per_second` of the prefill request. Duration shown in the poster = `timings.prompt_ms / 1000`. |
| **acceptance** | `draft_n_accepted / draft_n`; MTP health indicator. |
| **cache_n** | cached prompt tokens reported for the prefill request; must be 0 in these measurements. |

## Fresh-service result (Core 0036, 2026-12-25 02:11–02:19 CET)

After a fresh restart of both units. Raw file: [`benchmark/final-dual-nvfp4.json`](../benchmark/final-dual-nvfp4.json).

### Prefill

| Nominal | Actual prompt tokens | prompt time | tok/s | cache_n |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 964 | 0.22 s | 4,322.8 | 0 |
| 8,192 | 7,804 | 1.12 s | 6,972.4 | 0 |
| 32,768 | 31,204 | 4.36 s | **7,152.0** | 0 |
| 131,072 | 124,824 | 17.73 s | 7,041.6 | 0 |
| 262,144 | 249,664 | 38.37 s | 6,506.6 | 0 |
| 524,288 | 499,324 | 87.35 s | 5,716.6 | 0 |
| 1,000,000 | 952,385 | 203.85 s | **4,672.0** | 0 |

### Decode (wall tok/s)

| C | Round 1 | Round 2 | Mean | Server predicted mean | MTP acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 124.3 | 121.5 | **122.9** | 125.9 | 56.3 % |
| C2 | 193.4 | 196.1 | 194.7 | 101.6 | 58.7 % |
| C4 | 284.5 | 288.2 | 286.4 | 75.4 | 59.8 % |
| C8 | 394.1 | 407.4 | 400.7 | 53.8 | 58.9 % |
| C16 | 560.8 | 556.5 | **558.6** | 38.4 | 59.5 % |

The `server predicted mean` column is per request, not aggregate; compare it with the scaling note, not with the wall column.

**Versus the chunk4096 baseline** (24.12., two decode rounds): peak prefill +6.8 %, 1M +4.6 %, C1 +29.5 %, C2 +25.6 %, C4 +22.1 %, C8 +14.6 %, C16 +7.0 %. These are the delta labels in [`benchmark/poster.html`](../benchmark/poster.html). The poster's "scaling C16/C1" is 4.55× versus the baseline's 5.50× — the ratio is lower because C1 grew faster than C16, while all absolute throughputs are higher.

## C1 variance: 10 runs from the same core

The fresh run's 122.9 tok/s is not a guaranteed level. Across three C1 series on Core 0036 (4 + 4 + 2 rounds):

| Statistic | wall tok/s |
| --- | ---: |
| all 10 values | 124.9, 114.8, 128.2, 123.9, 111.7, 116.8, 112.0, 123.5, 104.0, 123.1 |
| mean | **118.3** |
| median | **119.9** |
| min–max | 104.0–128.2 |

For comparison, Core 2310's C1 series averaged about 103–107 tok/s, with a best series mean of 107.0 and a peak single value of 110.0. Therefore, report medians/means of repeated runs, not a single peak. Raw C1 values are in `benchmark/c1-series-dual.json`; the source runs are `benchmark/tune-dual-nvfp4-c1x4.json`, `benchmark/tune-dual-nvfp4-c1x4b.json` and `benchmark/final-dual-nvfp4.json`.

## Prefill variance and first-run effects

The first prefill point after a fresh service can be low:

| Measurement | Value |
| --- | ---: |
| Full run, 1k, first point after restart | 4,322.8 tok/s |
| 1k repeats (4 runs, after the full run) | 5,520 / 5,443 / 5,500 / 5,495 tok/s · median **5,497** |
| Full run, 8k, first point after start | 6,972.4 tok/s (stable in this run) |
| Earlier cold 8k check | 5,106 first, then 6,745 / 6,979 / 6,862 tok/s |

The poster intentionally shows the fresh-service run; its 1k bar (4,323) is a first-run value. For a typical settled 1k number use the median 5,497. The prefill delta against Core 2310 in the report uses the median for 1k and the other six points from the same full run. Repeat data: [`benchmark/repeats/`](../benchmark/repeats/).

Other conditions that change numbers:

- **Sampling:** temperature 0 was requested with a fixed seed, but the core clamps temperature to 1.0; acceptance and output text vary between runs. The 25.12. validation confirmed this clamp and found acceptance-driven variance dominates C1; see [`experiments/validation_run/REPORT.md`](../experiments/validation_run/REPORT.md).
- Concurrent GPU/memory work and host restores change unified-memory state; keep the hosts quiet during measurement.
- The benchmark's warmup and `/v1/cache/reset` are part of the protocol. Do not compare numbers obtained with a warm prefix cache.
- The decode request's short prompt is included in the wall rate; the server predicted rate excludes it. Do not mix the definitions.

## Historical runs

All values in tok/s. `prompt` values are for actual prompt token counts in the order 964, 7,804, 31,204, 124,824, 249,664, 499,324, 952,385.

| Core / change | C1 | C2 | C4 | C8 | C16 | Prefill 1k / 8k / 32k / 131k / 262k / 524k / 1M |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 24.12. chunk4096 baseline | 94.9 | 155.1 | 234.5 | 349.6 | 522.0 | 4,199 / 6,389 / 6,696 / 6,510 / 6,064 / 5,379 / 4,467 |
| 24.12. chunk8192 (`…1550`) | 98.3 | 144.7 | 231.1 | 332.0 | 512.0 | 4,085 / 6,985 / 6,829 / 6,618 / 6,226 / 5,490 / 4,522 |
| 25.12. target head NVFP4 + clock (`…2310`) | 103.1 | 169.2 | 253.5 | 368.1 | 535.2 | 5,665 / 6,980 / 7,157 / 6,986 / 6,519 / 5,694 / 4,667 |
| 25.12. all dense NVFP4 (`…0008`) — rejected | 124.9 (mean C1) | — | — | — | — | 4,085 / 4,179 / 5,105 / 4,760 / 4,292 / 4,400 / 3,798 |
| 25.12. dual weights (`…0036`) 2-round series | 114.3 | 193.9 | 280.2 | 399.0 | 554.9 | 5,497 (median) / 6,864 / 7,143 / 6,889 / 6,470 / 5,639 / 4,625 |
| **25.12. dual weights, fresh-service run** | **122.9** | **194.7** | **286.4** | **400.7** | **558.6** | **4,323 / 6,972 / 7,152 / 7,042 / 6,507 / 5,717 / 4,672** |

The all-dense-NVFP4 core C1 is the mean of its four C1 runs (126.0 / 124.4 / 125.0 / 124.1); its raw prefill JSON is `benchmark/prefill-nvfp4-dense.json` in this repo.

## Quality and vision gates

`scripts/quality_smoke.py` (6 tests, `quality-dual-nvfp4.json`, all pass):

- `math_17x19` -> 323
- `logic_syllogism` -> Yes
- `python_add` -> correct `add(a, b)`
- `tool_call_weather_paris` -> `lookup_weather(city=Paris)`
- `vision_three_shapes` -> red circle, blue square, green triangle
- `needle_32k` -> `SILVER-OTTER-9137` at 30,344 prompt tokens

`scripts/vision_suite.py` (7 tests, `vision-dual-nvfp4.json`, all pass):

`color_shapes_order`, `ocr_code` (NEMO-7429), `count_red_blue` (red=5, blue=3), `color_sequence` (yellow, purple, orange), `bar_chart_tallest` (B, 37), `invoice_fields` (INV-58241, $1,279.40), `multi_image_compare` (DIFFERENT). 0.69–1.07 s per request.

Core 1550 (chunk8192), 2310 (target head + clock) and 0036 (dual) passed the quality gates 6/6 and vision 7/7. The weight-level smoke from 24.12. showed an NVFP4 decode of `layers.12.attention.indexer.wq_b` numerically equal to the b12x reference (maxdiff 0.0) and cos 0.99552 / relL2 0.0946 versus the original BF16 sample.

### Recheck 2026-12-25 10:44–10:49 (same core, 8.5 h uptime)

After the poster run the same live Core 0036 (uptime about 30,800 s) was checked again without changing its configuration:

- quality smoke **6/6**, vision **7/7** (`benchmark/quality-recheck-20261225-1045.json`, `benchmark/vision-recheck-20261225-1045.json`);
- an extended needle with target 1,000,000 passed: **952,244 actual prompt tokens**, needle in the middle, answer `SILVER-OTTER-9137` (`benchmark/quality-needle-1m-recheck-20261225.json`). That request took 205.7 s wall and 114 completion tokens; `/health` was still 200 afterwards.
- The same 1M run also repeated the six smoke tests: 6/6. The earlier 30,344-token needle test passed again before it.

**Limits:** the smoke tests are still smoke gates, not statistical quality measurements. The 26.12. [quality study](../experiments/quality_study/REPORT.md) adds corpus PPL, full-vocab KL, 4-sample task evals and staged attribution: against the official FP8/MXFP4 base the NVFP4-Spark cores show +3.00–4.09 % PPL and 0.143–0.173 nats mean symmetric KL. Its slices are small, there is no BF16 master, and task power is limited. The 1M needle covers one mid-context retrieval point only. A long-duration soak test is still missing.

## Clean-room replication (2026-12-25 13:22–13:30 CET)

A fresh source build and export on the same two hosts (fresh checkouts, fresh venv, empty kernel/core caches, all three patches, new signer/token) produced Core `gb10-tp2-202612251206`. Raw files: [`benchmark/cleanroom-20261225/final.json`](../benchmark/cleanroom-20261225/final.json).

- Graphs 60 (same), kernels **1,162 in 980 modules** versus 1,164 in 974 for Core 0036; `weights_bytes` in the export plan identical at 29,278,677,219.
- Decode wall means: **C1 120.7 · C2 197.8 · C4 280.7 · C8 394.7 · C16 563.3 tok/s**; changes versus the original fresh run −2.0 % to +1.6 %.
- Prefill: **5,525 / 6,752 / 7,190 / 6,922 / 6,452 / 5,670 / 4,626 tok/s** at 964 / 7,804 / 31,204 / 124,824 / 249,664 / 499,324 / 952,385 prompt tokens (`cache_n=0`). This benchmark ran after the quality tests, so the 1k point compares with the 5,497 repeat median, not the cold-start 4,323. Excluding 1k, prefill changed by −3.2 % to +0.5 %.
- Quality smoke 6/6, vision 7/7, 1M-target needle PASS at 952,244 prompt tokens. Fresh service startup was 27.1 s, loaded 36.03 GiB, with 187,328 KV pages and 3,762 snapshot slots (original: 36.39 GiB, 186,678 pages, 3,749 slots); those residual figures differ with free host memory and fresh tuning caches.

This is functional and performance reproduction, not byte-identical: see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the clean-room procedure, the two failed export attempts that exposed a missing core patch, and package-pin drift.

## Reproduce the poster

The checked-in poster derives from `benchmark/final-dual-nvfp4.json` and `benchmark/baseline-balanced.json`:

```bash
python3 benchmark/make_poster.py
# writes benchmark/poster.html
# render HTML at 1344×1038 (and with device scale factor 2 for 2688×2076):
# Chrome --headless=new --hide-scrollbars --window-size=1344,1038 --screenshot=...
```

The poster has two additional lower panels: the quality/long-context recheck (quality 6/6, vision 7/7, 952,244-token 1M-target needle) and a C1 optimization ladder (chunk4096 baseline 94.9 → chunk8192 98.3 → target-head+clock 103.1 → rejected all-dense-NVFP4 124.9 → dual mean 118.3 → dual fresh 122.9). Both panels are computed from the corresponding JSON files.

The generator computes the KPI numbers and deltas from the JSONs; it does not hard-code them (only the layout and labels are fixed). Exact numbers are not deterministic across hosts or runs; see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). The original benchmark files for historical cores (`final-chunk8192.json`, `final-lmhead-nvfp4-decode.json`, `prefill-lmhead-nvfp4-final.json`) are in `benchmark/` for the comparison.
