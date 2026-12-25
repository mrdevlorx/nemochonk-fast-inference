# NemoChonk NVFP4-Spark · Hyperflare TP2 on two DGX Spark

A reproducible serving recipe for `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` on two NVIDIA DGX Spark systems with [Hyperflare](https://github.com/abliter8-ai/hyperflare-inference) TP=2. The validated setup serves **1,048,576 tokens of context**, **16 request slots**, Pixtral vision and **MTP-3 speculative decoding**, with a **23.9M-token KV budget per rank** and **3,749 snapshot slots**.

Measured **2026-12-25** on two GB10 nodes (luna = rank 0, anna = rank 1), Ubuntu 24.04.5, CUDA 13.0, driver 580.196.07:

| Workload | Result |
| --- | ---: |
| Peak prefill | **7,152 tok/s** at 31.2k prompt tokens |
| 1M context run | **4,672 tok/s**, 952,385 tokens in 203.85 s |
| Decode wall, fresh run | **C1 122.9 · C2 194.7 · C4 286.4 · C8 400.7 · C16 558.6 tok/s** |
| C1 across 10 runs | **mean 118.3 · median 119.9 · range 104.0–128.2 tok/s** |
| Scaling C16/C1 | 4.55× |
| Versus the 24.12. chunk4096 baseline | Peak +6.8% · 1M +4.6% · C1 +29.5% · C16 +7.0% |
| Knowledge checks on the winning core | 6/6 quality smoke · 7/7 vision |
| Recheck after 8.5 h uptime (same core) | 6/6 quality · 7/7 vision · **1M-target needle passed** (952,244 actual prompt tokens, mid-context) |
| Clean-room source rebuild, 25.12. | **Passed**: fresh build/export/serve, 6/6 quality, 7/7 vision, 1M needle, full benchmark; 60 graphs, C1 mean 120.7 tok/s |

![NemoChonk NVFP4-Spark benchmark](benchmark/poster-1344x1038.png)

Full-size poster: [`benchmark/poster-2688x2076.png`](benchmark/poster-2688x2076.png) · source: [`benchmark/poster.html`](benchmark/poster.html) · raw run: [`benchmark/final-dual-nvfp4.json`](benchmark/final-dual-nvfp4.json). The extended lower band shows the quality/long-context recheck and the C1 optimization ladder. The poster compares a fresh-service run against the chunk4096 baseline; the 10-run average is the steadier C1 number.

**Reproducibility:** the setup, checkpoint revision, source commits and measurement procedure are pinned. Exact throughput values are **not** a guarantee: on the same core, ten C1 runs ranged from 104.0 to 128.2 tok/s (mean 118.3). A full clean-room source build, export, serve, gate and benchmark test on the same two hosts passed on 25.12. (quality 6/6, vision 7/7, 1M needle PASS; decode and prefill within the documented variance). See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for verified hashes, the pinned Python package snapshot (appendix `deploy/requirements.lock`), the small residual differences and gaps.

## What this repository contains

- **The complete serving recipe:** exact checkpoint revision, pinned engine commits, build notes, export flags, service units and API checks.
- **The changes that make the NVFP4 repack work on Hyperflare:** three tested patch bundles (core export window, publisher metadata fallback + Mistral-5 recipe changes) covering the dense NVFP4 loader, NVFP4 target head, decode-only dual weights and memory accounting.
- **The decisions:** what was chosen, what was rejected and which numbers drove each choice, including the rejected all-NVFP4 dense path that broke the prefill budget.
- **The evidence:** fresh and historical benchmark JSONs, benchmark/quality/vision scripts, poster source and the measured-results notes.
- **Limits:** no claim of a complete quality audit; the known open points are written down in [`docs/DECISIONS.md`](docs/DECISIONS.md) and [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md).

This repo does **not** redistribute model weights or compiled engine binaries. It contains configuration, scripts, measurements, three patches and a **source snapshot** of the pinned core commit (`vendor/hyperflare-inference-434b732f.bundle`, Apache-2.0) because that lab-local commit is no longer served by GitHub; recipes and FlashInfer are cloned from their pinned upstream commits. The model files are under the Mistral 5 Ecosystem Open-Weight License; see [docs/LICENSES.md](docs/LICENSES.md).

## The setup at a glance

| Part | Value |
| --- | --- |
| Model checkpoint | `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` @ `1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465` |
| Base model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` — 95.2B total, 6.7B active MoE, 512 routed experts, 10 routed/token, Pixtral vision, 1M-token native context |
| Checkpoint size | 57.19 GB / 53.26 GiB, four consolidated shards |
| Text stack | Mistral-5 hybrid: GDP linear attention, sparse MQA, dense FFN blocks, latent MoE with shared experts |
| Engine | Hyperflare (`flare`) + Ignition / b12x / FlashInfer |
| Engine pins | Hyperflare `434b732f30e3522d6c27b844be1b2cf6b7d83f1a` (v0.7.11-10-g434b732f), recipes `9c9d48606eda60b89e3028c3be4ac2c8b91a5818`, FlashInfer fork `89f68c22b6bbf1ef986ac054f59608c49f16ede2` |
| Hardware | 2× DGX Spark (NVIDIA GB10, sm_121, 121 GiB unified memory each, 20 CPUs each), direct ConnectX-7 RoCE fabric |
| Software | Ubuntu 24.04.5, kernel 7.0.0-1027-nvidia, NVIDIA driver 580.196.07, CUDA 13.0 compiler, Python 3.12.16, PyTorch 2.14.1+cu132 |
| Tensor parallel | TP=2, one rank per host, `--roce-ring`, `--offline`, `--no-advertise` |
| Serving | HTTP on rank 0 port 8000, 16 slots, 1,048,576-token context, MTP depth 3, scheduler `balanced` |
| Serving flags | `--no-gpu-kv-codec`, `--gdp-quantization mxfp8`, `--draft-head-quantization nvfp4`, `--prefill-chunk-size 8192`, `--memory-limit -8G` |
| GPU clocks | persistent `nemochonk-gpu-clock.service`: `nvidia-smi -lgc 3003,3003`; real clocks under load ≈2,500 MHz instead of ≈2,184 MHz |
| Current core | `gb10-tp2-202612250036`: 60 CUDA graphs, 1,164 kernels, 36.39 GiB loaded, 71.92 GiB cache budget, 186,678 KV pages (=23,894,784 tokens), 3,749 snapshot slots |

The checkpoint keeps the 512 routed experts as native **MXFP4**, embeddings and Pixtral vision as BF16; MTP layers keep their original mixed formats (`mtp_linear` is BF16), and the dense trunk plus `lm_head` are **NVFP4** (E2M1, group-16 E4M3 block scales, FP32 global scale). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the data path and [`docs/RECIPE.md`](docs/RECIPE.md) for the loader details.

## Quick start

> Two DGX Spark nodes with the same driver/CUDA/pinned source state are required. Commands use `$HYPERFLARE_ROOT` for the directory containing the `core/`, `recipes/` and `flashinfer/` checkouts.

1. **Clone and pin the engine** (details and prerequisites: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)):

   ```bash
   export HYPERFLARE_ROOT="$HOME/.local/share/eurokitty/engines/hyperflare"
   mkdir -p "$HYPERFLARE_ROOT" && cd "$HYPERFLARE_ROOT"
   # exact core pin is no longer served by GitHub; use the bundled source snapshot
   git clone "$(git rev-parse --show-toplevel)/vendor/hyperflare-inference-434b732f.bundle" core
   git -C core checkout --detach 434b732f30e3522d6c27b844be1b2cf6b7d83f1a
   git clone https://github.com/abliter8-ai/hyperflare-recipes.git recipes
   git -C recipes checkout --detach 9c9d48606eda60b89e3028c3be4ac2c8b91a5818
   git clone https://github.com/abliter8-ai/flashinfer.git flashinfer
   git -C flashinfer checkout --detach 89f68c22b6bbf1ef986ac054f59608c49f16ede2
   ```

2. **Apply the tested patches** on both hosts:

   ```bash
   ./scripts/apply-patches.sh
   ```

3. **Download the model** on both hosts (the revision is pinned):

   ```bash
   export MODEL_DIR="$HOME/models/hf/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark"
   hf download elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark \
     --revision 1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465 --local-dir "$MODEL_DIR"
   cp deploy/checkpoint-config.json "$MODEL_DIR/config.json"   # required 56-byte architecture shim
   ```

4. **Export the TP2 core** on the two hosts with the patched recipe. The full command, environment variables and pitfalls are in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). In short: run `ignition export` on rank 0, `ignition join` on rank 1 with the same checkout state, and export with `FLARE_DEVICE_WINDOW_HIGH=1` on both hosts.

5. **Install the user units** (`deploy/nemochonk.service`, `deploy/nemochonk-rank1.service`, `deploy/nemochonk-gpu-clock.service`) and the env file from `deploy/flare.env.example`, then start both ranks.

6. **Check the service:**

   ```bash
   curl -fsS http://100.64.0.7:8000/health
   curl -fsS http://100.64.0.7:8000/v1/models
   curl -fsS http://100.64.0.7:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{"model":"elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark","messages":[{"role":"user","content":"Say OK"}],"max_tokens":32}'
   ```

7. **Measure it** with [`scripts/nemochonk_bench.py`](scripts/nemochonk_bench.py); protocol and expected numbers are in [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md).

## Why this recipe looks like this

The three non-obvious choices are documented with their measurements:

1. **Two weight sets, not one.** Prefill keeps MXFP8 weights; Decode and Verify use NVFP4 copies of the block dense weights. A full NVFP4 dense conversion got C1 124.9 tok/s but lost up to **40.1 %** prefill, so it was rejected. The dual-weight core gives C1 118.3 tok/s mean (fresh run 122.9) with at most **2.9 %** prefill loss.
2. **The target `lm_head` is NVFP4 again** (Core 2310), quantized after the draft head was derived from the BF16 shard. This was the first big single-step gain and is kept in the dual-weight core.
3. **Chunk 8192, MTP-3 and balanced scheduling stay.** Chunk 8192 improved 8k prefill by 9.3 % and ≥32k by 2–3 %; MTP-1/2/4 and the throughput scheduler were slower. See [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Upstream links

| What | Link |
| --- | --- |
| Used checkpoint | [elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark](https://huggingface.co/elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark) |
| Base model | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Larger sibling (not tested) | [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) |
| Hyperflare inference (used fork) | [abliter8-ai/hyperflare-inference](https://github.com/abliter8-ai/hyperflare-inference) · upstream [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) |
| Hyperflare recipes (used fork) | [abliter8-ai/hyperflare-recipes](https://github.com/abliter8-ai/hyperflare-recipes) · upstream [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes) |
| FlashInfer (used fork) | [abliter8-ai/flashinfer](https://github.com/abliter8-ai/flashinfer) |
| euroKitty installer (used for the original lab install) | [abliter8-ai/euroKitty](https://github.com/abliter8-ai/euroKitty) |
| Built-in vLLM recipe in the checkpoint (not used here) | [spark-recipe in the model card](https://huggingface.co/elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark) · [mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) · [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) |

## Repository map

| File | Use |
| --- | --- |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Install, patch, export, serve, verify |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Data path, weight formats, dual-weight flow, engine |
| [`docs/RECIPE.md`](docs/RECIPE.md) | Detailed loader and quantization recipe |
| [`docs/ENGINE.md`](docs/ENGINE.md) | How Hyperflare/Ignition/b12x map onto this model |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Every accepted and rejected lever, with evidence and limits |
| [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) | Measurement protocol, results, variability, gates |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | What is pinned by another pair, verified hashes, expected variance, remaining gaps |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | Known failure modes and their fixes |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | Terms: NVFP4/MXFP8, GDP, MTP, core, page, snapshot slot |
| [`docs/LICENSES.md`](docs/LICENSES.md) | Licenses, attributions, what is not redistributed |
| [`patches/`](patches/) | Tested patch bundles for the pinned commits |
| [`deploy/`](deploy/) | systemd user templates and env example |
| [`scripts/`](scripts/) | Patch applier, benchmark, quality and vision suites |
| [`benchmark/`](benchmark/) | Measurement JSONs, poster source and images |
| [`CHANGELOG.md`](CHANGELOG.md) | State history from 24.12. to 25.12.2026 |

## Known limits

- Only quality smoke tests (6) and vision tests (7) were run. There is **no** perplexity or logits comparison against the BF16 model or the official checkpoint.
- A 1M-target needle passed in the 25.12. recheck (952,244 actual prompt tokens, needle mid-context); the earlier ~30,344-token needle also passes. No long-running soak test yet.
- The 10-run C1 mean is 118.3 tok/s; a single fresh-service run reached 122.9 tok/s. The first 1k prefill after a restart was 4,323 tok/s while four repeats gave a median of 5,497 tok/s. Report medians/series, not peaks.
- The target head NVFP4 and GPU clock lock were introduced in the same core; their individual contributions were not isolated.
- The dual-weight decode copies are a second quantization (MXFP8 → NVFP4), not the native checkpoint weights.
- This is a lab-validated single deployment, not a production-hardened cluster or an upstream-supported configuration.

## License

Original material in this repository is available under the Apache License 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md)). The model checkpoint and weights are not included and remain under the **Mistral 5 Ecosystem Open-Weight License**. Hyperflare, recipes and FlashInfer are Apache-2.0; euroKitty is MIT + NO CLAUDE. See [`docs/LICENSES.md`](docs/LICENSES.md).

Not affiliated with Mistral AI, NVIDIA, abliter8.ai or the model publisher. Names are used for attribution.
