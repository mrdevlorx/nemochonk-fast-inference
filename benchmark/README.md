# Benchmark data

These are the raw JSON files behind the tables in [`../docs/BENCHMARKING.md`](../docs/BENCHMARKING.md) and the poster. Every file was produced by `nemochonk_bench.py`, `quality_smoke.py` or `vision_suite.py` against `http://100.64.0.7:8000` in the lab. They are the lab's own measurements, not vendor benchmarks.

| File | What it is |
| --- | --- |
| `final-dual-nvfp4.json` | **Current** fresh-service full run: 2026-12-25 02:11–02:19 CET, Core `gb10-tp2-202612250036`, 2 decode rounds, 7 prefill lengths, `cache_n=0` |
| `baseline-balanced.json` | 24.12. chunk4096 baseline used for poster deltas |
| `final-chunk8192.json` | 24.12. chunk8192 baseline (Core 1550) |
| `final-lmhead-nvfp4-decode.json` | Core 2310 (target head NVFP4 + clock) decode curve |
| `prefill-lmhead-nvfp4-final.json` | Core 2310 prefill curve |
| `quality-dual-nvfp4.json` | 6 quality smoke tests on Core 0036 (6/6) |
| `vision-dual-nvfp4.json` | 7 vision tests on Core 0036 (7/7) |
| `quality-recheck-20261225-1045.json`, `vision-recheck-20261225-1045.json` | repeat after 8.5 h uptime: 6/6 and 7/7 (source for poster gate band) |
| `quality-needle-1m-recheck-20261225.json` | extended 1M-target needle: pass at 952,244 actual prompt tokens (plus 6/6 smoke) |
| `tune-nvfp4-dense-c1x4.json`, `prefill-nvfp4-dense.json` | rejected all-dense-NVFP4 experiment (C1 124.9, prefill −40.1 % at 8k) used for the poster ladder |
| `c1-series-dual.json` | 10 C1 wall values from three series on 0036 (mean 118.3, median 119.9) |
| `tune-dual-nvfp4-c1x4.json`, `tune-dual-nvfp4-c1x4b.json` | two 4-round C1 series on 0036 |
| `final-dual-nvfp4-decode.json`, `prefill-dual-nvfp4-full.json` | earlier full-run pieces on 0036 (2-round decode, prefill with the 4,335 first 1k value) |
| `tune-lmhead-nvfp4-final-c1x4.json` | Core 2310 best 4-run C1 series (mean 107.0, peak 110.0) |
| `repeats/` | 1k and 8k prefill repetitions showing first-run effects |
| `cleanroom-20261225/` | fresh source build/export/serve test from 25.12.: full benchmark, quality, vision and 1M-needle JSONs, logs and a README with the comparison |
| `poster-1344x1038.png`, `poster-2688x2076.png` | final extended poster images (quality recheck + C1 ladder) |
| `poster.html` | poster source (generated) |
| `make_poster.py` | poster generator; reads `final-dual-nvfp4.json` + `baseline-balanced.json` with no hard-coded KPI numbers |

The JSON files are the original benchmark outputs, including `health`, `models`, `metrics_before_excerpt`, `cache_reset`, `warmup`, per-round `decode`/`prefill`, timings and `metrics_after_excerpt`. They still contain the lab endpoint in `"base"`; change that field only if you are re-running against your own endpoint.

## Column definitions

`decode[c][r].wall_completion_tokens_per_s` is total completion tokens divided by wall time of the wave (includes the short prompt and HTTP). `mean_predicted_tokens_per_s` is the server-side decode rate per request. `draft_accept_rate` is `draft_n_accepted / draft_n`. For prefill, `prefill[i].prompt_tokens_per_s` and `prompt_ms` come from the server timing; `actual_prompt_tokens` is the `/tokenize` count and `cache_n` must be 0.

## Reproduce

```bash
cd "$(git rev-parse --show-toplevel)"
python3 scripts/nemochonk_bench.py --base http://<rank0>:8000 \
  --model elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark \
  --out /tmp/final-dual-nvfp4.json --mode all \
  --concurrencies 1,2,4,8,16 --decode-rounds 2 --decode-tokens 512 \
  --prefill-targets 1024,8192,32768,131072,262144,524288,1000000 \
  --prefill-tokens 64

python3 scripts/quality_smoke.py --base http://<rank0>:8000 \
  --model elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark \
  --out /tmp/quality-dual-nvfp4.json
python3 scripts/vision_suite.py --base http://<rank0>:8000 \
  --model elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark \
  --out /tmp/vision-dual-nvfp4.json

# extended recheck from 25.12. 10:45: 1M-target needle plus the six smoke tests
python3 scripts/quality_smoke.py --base http://<rank0>:8000 \
  --model elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark \
  --needle-target 1000000 --out /tmp/quality-needle-1m-recheck.json

python3 benchmark/make_poster.py        # rewrites benchmark/poster.html from the two JSONs
```

`final-dual-nvfp4.json` was a fresh-service run: stop/start both units beforehand, wait for 200 `/health`, let the benchmark warmup run. Its 1k prefill bar (4,323 tok/s) is a first-run value; the 10-run C1 mean is the steadier decode number. See the variability section in `../docs/BENCHMARKING.md`.
