# Changelog

### 2026-12-25 — reproducibility audit

- Added [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md): pins, verified hashes, expected variance and remaining gaps.
- Added [`deploy/checkpoint-config.json`](deploy/checkpoint-config.json): the 56-byte root `config.json` architecture shim that the lab added to the checkpoint (the Hub repo has none). `docs/DEPLOYMENT.md` now copies it after download.
- Documented how to create the shared `~/.config/flare/rendezvous.token`; the previous text only referenced the path.
- Added [`deploy/requirements.lock`](deploy/requirements.lock): 97-distribution snapshot of the validated `core/.venv` (four editable local packages listed in comments).
- Added the 1M-target quality recheck command and raw all-dense-NVFP4 prefill data reference; fixed stale "no 1M needle" and "prefill not in repo" notes.

All dates are 2026, Europe/Berlin. This repo assembles the lab history; the
version number is for the documentation bundle, not for Hyperflare.

## 1.0.0 — 2026-12-25

- First public-ready snapshot of the two-DGX-Spark NemoChonk NVFP4-Spark recipe.
- Pinned model revision, Hyperflare/recipes/FlashInfer commits and tested hardware/software versions.
- Added merged `patches/0001-core-storage-high-window.patch` and `patches/0002-recipes-mistral5-nvfp4-dual.patch`; both apply cleanly to the pinned commits.
- Added deployment guide, architecture/data-path description, recipe details, engine notes, decisions and troubleshooting.
- Added benchmark/quality/vision scripts, raw benchmark files, C1 variance data and poster source.
- Documented the active Core `gb10-tp2-202612250036`: 60 graphs, 1,164 kernels, 36.39 GiB loaded, 71.92 GiB cache budget, 186,678 KV pages (23,894,784 tokens), 3,749 snapshot slots, 16 slots, 1M context, MTP-3.
- Extended poster (`poster-1344x1038.png`, `poster-2688x2076.png`): added quality/long-context recheck band (6/6 quality, 7/7 vision, 952,244-token 1M needle) and C1 optimization ladder including the rejected all-dense-NVFP4 stage.
- Added quality recheck raw JSONs and 1M-needle result to `benchmark/`.

## Lab history before this repo

### 2026-12-25 — target-head NVFP4, GPU clock, dual weights

- 10:45 quality recheck on the same Core 0036 after 8.5 h uptime: quality 6/6, vision 7/7; extended 1M-target needle passed at 952,244 actual prompt tokens. Data in `benchmark/*recheck-20261225*.json`.

- Proved that all dense weights in NVFP4 (`gb10-tp2-202612250008`) gave C1 124.9 tok/s but lost up to 40.1 % prefill at 8k; rejected.
- Built dual weights (`gb10-tp2-202612250036`): prefill MXFP8, decode/verify NVFP4 copies. C1 mean over 10 runs 118.3 (median 119.9, range 104.0–128.2), prefill max −2.9 % vs 2310. Quality 6/6, vision 7/7.
- Target `lm_head` NVFP4 after draft-head derivation (Core `gb10-tp2-202612242310`) plus persistent GPU clock lock; combined C1 103.1, C16 535.2 tok/s.
- Fresh-service full run and new poster generated on 25.12. 02:11–02:19 CET: C1 122.9, C16 558.6, peak prefill 7,152 tok/s, 1M 4,672 tok/s in 203.85 s.
- Rejected in tuning: MTP-1/2/4, fixed MTP width 4, alpha 0.8/1.2, native dense activations, autotune audit, throughput scheduler, MXFP8 target head.

### 2026-12-24 — NVFP4-Spark in Hyperflare

- Switched from the earlier EXL3/euroKitty setup (22.12.) to `NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`.
- Added dense-NVFP4 schema and loader: NVFP4 → BF16 → MXFP8 for attention/dense FFN/shared experts; native MXFP4 routed experts untouched; `mtp_linear.qscale_weight` orphan handled.
- Added VA device-window workaround for the two-host export; exported Core `…1550` after chunk 4096 → 8192.
- Added accounting hook that uses the qualified Nano layout for this checkpoint.
- Baseline on 24.12.: CFG chunk8192; C1 98.3, C16 512.0 tok/s; prefill 4,085…4,522 tok/s; quality 6/6, vision 7/7.
- Created first benchmark poster (saved separately in the lab; not part of this repo).

### 2026-12-22 — earlier EXL3 setup (historical, not part of this recipe)

- NemoChonk Nano 95B-A7B GSQ-RCO EXL3-3.16bpw with Hyperflare on TP2 and an abliteration sidecar. Replaced on 24.12.; its service units are disabled and its core is not the recipe documented here. Kept only as background for why the current NVFP4-Spark path was chosen.
