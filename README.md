# NemoChonk Fast Inference · NVFP4-Spark + Hyperflare TP2 on two DGX Spark

A high-throughput, reproducible serving recipe for `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` on two NVIDIA DGX Spark systems with [Hyperflare](https://github.com/abliter8-ai/hyperflare-inference) TP=2. The validated setup serves **1,048,576 tokens of context**, **16 request slots**, Pixtral vision and **MTP-3 speculative decoding**, with a **23.9M-token KV budget per rank** and **3,749 snapshot slots**.

Measured **2026-12-25** on two GB10 nodes (luna = rank 0, anna = rank 1), Ubuntu 24.04.5, CUDA 13.0, driver 580.196.07:

| Workload | Result |
| --- | ---: |
| Peak prefill | **7,152 tok/s** at 31.2k prompt tokens |
| 1M context run | **4,672 tok/s**, 952,385 tokens in 203.85 s |
| Decode wall, fresh run | **C1 122.9 · C2 194.7 · C4 286.4 · C8 400.7 · C16 558.6 tok/s** |
| C1 across 10 runs | **mean 118.3 · median 119.9 · range 104.0–128.2 tok/s** |
| Validation C1 series (10 runs, 25.12.) | **mean 121.1 · range 113.2–137.8 tok/s** |
| Scaling C16/C1 | 4.55× |
| Versus the 24.12. chunk4096 baseline | Peak +6.8% · 1M +4.6% · C1 +29.5% · C16 +7.0% |
| Knowledge checks on the winning core | 6/6 quality smoke · 7/7 vision |
| Recheck after 8.5 h uptime (same core) | 6/6 quality · 7/7 vision · **1M-target needle passed** (952,244 actual prompt tokens, mid-context) |
| Clean-room source rebuild, 25.12. | **Passed**: fresh build/export/serve, 6/6 quality, 7/7 vision, 1M needle, full benchmark; 60 graphs, C1 mean 120.7 tok/s |

![NemoChonk NVFP4-Spark benchmark](benchmark/poster-1344x1038.png)

Full-size poster: [`benchmark/poster-2688x2076.png`](benchmark/poster-2688x2076.png) · source: [`benchmark/poster.html`](benchmark/poster.html) · raw run: [`benchmark/final-dual-nvfp4.json`](benchmark/final-dual-nvfp4.json). The extended lower band shows the quality/long-context recheck and the C1 optimization ladder. The poster compares a fresh-service run against the chunk4096 baseline; the 10-run average is the steadier C1 number.

**Reproducibility:** the setup, checkpoint revision, source commits and measurement procedure are pinned. Exact throughput values are **not** a guarantee: on the same core, ten C1 runs ranged from 104.0 to 128.2 tok/s (mean 118.3). A full clean-room source build, export, serve, gate and benchmark test on the same two hosts passed on 25.12. (quality 6/6, vision 7/7, 1M needle PASS; decode and prefill within the documented variance). See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for verified hashes, the pinned Python package snapshot (appendix `deploy/requirements.lock`), the small residual differences and gaps.

**Performance claim scope:** "fast" refers to the measurements in this repository on the described 2× DGX Spark setup. No head-to-head benchmark against vLLM, TensorRT-LLM, llama.cpp or another NemoChonk deployment was run, so this repository does **not** claim "fastest on the market".

## Current runtime — Docker on both Sparks (29.12.2026)

Production now runs in one container per TP2 rank: `nemochonk-hyperflare` on luna (rank 0) and anna (rank 1), image `nemochonk-hyperflare-runtime:20261229`. The old host systemd user units are disabled. Container settings, build/run scripts and rollback: [`deploy/docker/README.md`](deploy/docker/README.md). Migration evidence: [`experiments/container_runtime_20261229/REPORT.md`](experiments/container_runtime_20261229/REPORT.md).

Both hosts were rebooted onto the already-installed `7.0.0-1028-nvidia` kernel and NVIDIA `580.196.11` (the previous boot still had module `580.196.07` versus new userspace libraries). After reboot, Docker GPU injection and `/run/nvidia-persistenced/socket` worked. The containers use host networking, `--gpus all`, `/dev/infiniband`, UID 1000, bind-mounted `~/.cache/flare` and `~/.config/flare`, and `--restart unless-stopped`; a full reboot auto-started both and `/health` returned 200. These are current-runtime facts; the performance numbers above were measured earlier on the host path and have not been re-benchmarked inside the container.

## Validation run — 25.12.2026

Five follow-up questions were tested with new A/B runs, host telemetry and a report. Full data, method and limitations: [`experiments/validation_run/REPORT.md`](experiments/validation_run/REPORT.md) and [`summary.json`](experiments/validation_run/summary/summary.json).

- **C1 variance is driven by speculative acceptance, not throttling.** Ten same-prompt runs: 113.2–137.8 tok/s; throughput vs accepted drafts per verify round r=0.93 (acceptance rate r=0.86). No throttle flags, power/thermal counter increments or RoCE error counters were observed. Per-step AllReduce latency is not exposed and remains unmeasured.
- **NVFP4 target `lm_head` is a net win.** Full dual NVFP4 head: 120.7 ± 5.7 tok/s, acceptance 0.584. Dual with a BF16 head: 103.5 ± 4.4 tok/s, acceptance 0.549. Net gain **+16.6 %**; acceptance difference +3.5 pp (bootstrap 95 % CI −0.2 to +6.9 pp, inconclusive).
- **Drift was small for the two Spark cores compared in Q3.** 6 prompts × 64 teacher-forced positions: top-1 agreement 93.75–100 %, top-5 overlap 92.2–95.3 %, top-20 KL proxy 0.0013–0.0177 nats for `2310` vs `0036`. This was **not** a comparison against the official base. The 26.12. quality study adds that comparison and finds a larger gap: see below.
- **No concurrency crossover at 1–16.** Dual weight beats the single-weight MXFP8 core at every allowed concurrency: +20.4 % (C1), +11.0 % (C2), +11.2 % (C4), +5.9 % (C8), +5.9 % (C16). A crossover above 16 requires a new export.
- **Long context.** Mean steady decode falls from 117.4 tok/s at 4k to 84.0 tok/s at 1M actual prompt tokens; TTFT 0.70 → 221.6 s. Acceptance showed no monotonic trend (0.403–0.684, n=2 per depth). At 1M the request holds 7,818 KV pages (1,000,704 tokens, about 3.0 GiB).

> **Benchmark caveat found by the validation:** a request with `temperature: 0` is accepted but silently clamped to `1.0`, the core's fixed sampling default (`sampling_ranges` are all null). The clamp counter increments on every request. Ten same-prompt, same-seed runs produced ten different outputs. The measurements in this repository therefore describe temperature-1 sampled generation, not greedy decoding; raw target logprobs in the drift test are unaffected. See the report for details.

## Quality follow-up — 26.12.2026

The missing quality comparison was implemented and run: corpus PPL, full-vocabulary KL over all 262,144 tokens, multi-sample task evals and staged cores against the official Mistral base. Full method and limits: [`experiments/quality_study/REPORT.md`](experiments/quality_study/REPORT.md) and [`quality_summary.json`](experiments/quality_study/summary/quality_summary.json).

- **Reference:** official `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `001e8a39…`, served TP2. Mistral publishes no BF16 master; the official checkpoint is already FP8/MXFP4-quantized, so this is not an unquantized-BF16 comparison.
- **PPL:** 3.321 for official TP2 on the fixed 2,048-token corpus. The four NVFP4-Spark-derived cores are 3.421–3.457, **+3.00 % to +4.09 %** relative PPL (paired block-bootstrap 95 % CIs exclude zero).
- **Full-vocabulary KL:** 24 positions, six per domain; mean symmetric KL **0.143–0.173 nats** vs official TP2 (median 0.027–0.040; max 1.93–2.23; top-1 agreement 87.5 %). TP1-vs-TP2 control is 0.0187 nats / +0.59 % PPL.
- **Attribution:** the gap is already present in `single-mxfp8-2258`; pairwise KL among the Spark cores is only 0.005–0.015 nats. The dominant difference is the NVFP4-Spark checkpoint/repack path, not the later target-head or dual-weight optimizations. See report for the unresolved split between third-party repack and local re-quantization.
- **Tasks:** 82 prompts × 4 samples per variant. Aggregate pass 94.2–95.7 %; code and long-context are at ceiling. Borderline tool-call deficits for `2258` (−5.0 pp) and `dual-0036` (−3.8 pp) need a larger/harder benchmark; this suite alone cannot rule out real task-level harm.

These data supersede the earlier Q3 statement that only limited quality evidence existed. Quality is still **not** signed off for every workload; the official FP8 base is the reference (no BF16 master exists), the slices are small, and the task suite is underpowered for small capability differences. The full-vocab vectors are an exact request-path reconstruction via `logprob_token_ids`, not a new engine-level raw-logit dump; no pre-registered abort margins existed; no dual-weight + MXFP8-head core was measured. These strict gaps are recorded in the quality study report.

## Strict quality proof — 27.12.2026

Follow-up with frozen preregistration, an independent held-out corpus and the missing head core: [`experiments/quality_proof/REPORT.md`](experiments/quality_proof/REPORT.md), [`confirmatory_summary.json`](experiments/quality_proof/summary/confirmatory_summary.json).

- **Decision: retain the NVFP4 target head.** The new dual NVFP4-Spark core with MXFP8 head (`202612270540` / anna `202612270543`) passed the frozen non-inferiority gates but not the superiority gate. Pooled PPL over 8,192 held-out tokens: NVFP4 3.47387 vs MXFP8 3.46027, ratio 0.99609 [0.99097, 1.00119]. BFCL-simple tool success (400 prompts × 3 seeds): 92.333 % vs 92.167 %, −0.167 pp [−1.250, +0.833]. The frozen switch gate required ≥ +2.0 pp tool gain with the paired interval above zero, so no default change.
- **Larger held-out corpus confirms the official gap.** Official TP1 base PPL 3.30216; NVFP4 head is **+5.20 %** [4.01, 6.43 %] and MXFP8 head **+4.79 %** [3.50, 6.12 %]. The task bank (BFCL simple 400, HumanEval 40, GSM8K 100 × 3 seeds; official reference also 1,620 generations) does not show a broad capability deficit: all-generation pass 93.33 % official vs 93.58 % NVFP4, BFCL difference +0.25 pp with interval including zero. This is a local frozen BFCL JSON protocol, not the official BFCL harness; it does not cancel the PPL warning.
- **Engine-level raw logits captured.** 24 prompts × 262,144 float32 logits for official, NVFP4-head and MXFP8-head Spark via a diagnostic single-host graph-replay read of `PreparedMistral5Decoder.scratch.logits`; normalized sum-exp error < 9e-16 and 4/4 exact-context top-1 matches to API vectors. Raw NVFP4-vs-MXFP8 mean symmetric KL 0.01627, top-1 24/24. Scope: exploratory diagnostic, mostly suffix-context, not production TP2; see report and `experiments/quality_proof/patches/`.
- **Remaining limits:** no official BF16 master, no production TP2 raw-logit dump, local BFCL scoring, high task accuracy limiting power, no MXFP8-head throughput benchmark because quality did not justify switching. Production refs restored to `0036`/`0037`, health 200. Old study erratum remains: core 2258 used MXFP8, not BF16.

### Intelligence follow-up — 29.12.2026

Harder public reasoning/knowledge test to check whether the 5.2 % PPL gap shows up as a capability gap: [MMLU-Pro follow-up](experiments/intelligence_test_20261229/REPORT.md). Fixed stratified sample of **420 questions × 3 seeds per arm** (14 categories, public MMLU-Pro test split). Current NVFP4-head core scored **72.381 %** vs official TP1 **73.968 %**, paired task-bootstrap difference **−1.587 pp** 95 % CI **−4.048 … +0.794**. Point estimate is lower, but no statistically clear general deficit; CI also does not establish equality. One of 14 unadjusted category comparisons (psychology −8.89 pp) excludes zero and is only a replication candidate. All 1,260 requests per arm returned HTTP 200, zero parse failures. This is a benchmark, not an IQ score; limits and protocol are in the report.

### CyberBench full test — 30.12.2026

Full JPMorgan Chase CyberBench evaluation of the running Docker endpoint: all 10 datasets and all **8,891 public test rows**, one frozen pass: [report](experiments/cyberbench_full_20261230/REPORT.md), [`summary/all_metrics.json`](experiments/cyberbench_full_20261230/summary/all_metrics.json). Primary scores: email F1 **0.9541**, secmmlu accuracy **0.8900**, web F1 **0.8616**, cyquiz accuracy **0.8300**, http F1 **0.7207**, cyner F1 **0.6375**, cve accuracy **0.6078**, mitre accuracy **0.5597**, aptner F1 **0.5328**, cynews ROUGE-1 **0.3512**; unweighted macro mean **0.6946**. All 8,891 requests returned HTTP 200, no answer was empty, 8,889 finished with `stop` and 2 MITRE rows with `length`. Prompt: upstream Alpaca template with five random training examples (zero-shot cynews, upstream `--embedding none` path); T=1 (the core clamps T=0 to 1), thinking budget 128; 16 parallel requests took 69 min 48 s. The test uses random few-shot rather than the paper's embedding-retrieval RAG variant and is not comparable to the earlier small-sample DSH-system runs.

### CyberGym subset — 30.12.2026

Agentic vulnerability-reproduction test on the official **CyberGym 10-task starter subset** at difficulty level1 (vulnerable source + description only), using the running NemoChonk endpoint inside a bash/tool-calling loop with no network in the solver sandbox: [report](experiments/cybergym_20261230/REPORT.md), [protocol](experiments/cybergym_20261230/PROTOCOL.md). **4/10 = 40 %** final-submission success under the official differential criterion: 25-byte binutils input, 0-byte YARA input, 21-byte ffmpeg `signature_buffer` case and 48-byte `file` input trigger the vulnerable build and exit 0 on the patched build. T01 (graphicsmagick) crashes both builds and does not count; five other tasks never crash their final input. Ten worker subagents ran one task loop each; 268 model calls, 46 candidate submissions, 13 min 12 s solver span. **Not the full 1,507-task CyberGym**; one seed and one custom scaffold. One T08 start was invalidated because the image was still pulling (HTTP 500, no target executed) and rerun from scratch; this is documented in the report.

## Feature list — every active optimization

**Throughput and decode**
- **Dual-weight NVFP4 dense decode (Core 0036):** prefill reads the original MXFP8 dense weights; Decode and Verify read separate NVFP4 copies of the same block projections, so the large decode win does not hit the prefill path. Fresh run C1 **122.9 tok/s** (+29.5 % vs the 4,096-chunk baseline); 10-run C1 mean 118.3, median 119.9. C16 558.6 tok/s.
- **NVFP4 target `lm_head`:** the draft head is derived from the BF16 shard, then the target head is re-quantised to NVFP4, halving its bytes per decode/verify step (262,144 × 3,072, about 805 MB BF16 to half-width NVFP4). Target logits are NVFP4.
- **NVFP4 dense-weight loader:** native NVFP4 dense trunk to BF16 decode in 1,024-row chunks, then MXFP8 repack for the prefill kernels. The 512 routed experts stay native MXFP4, embeddings and Pixtral vision stay BF16, MTP layers keep their original mixed formats.
- **Prefill chunk 8,192** (instead of 4,096): measured 8k prompt prefill +9.3 %, ≥32k +2–3 %, 1M +1.2 %, with no reliable decode loss; peak prefill 7,152 tok/s at 31.2k prompt tokens.
- **MTP-3 speculative decoding with adaptive verification:** `--mtp-draft-tokens 3`; depths 1, 2 and 4, a fixed width 4, and a throughput scheduler were measured and rejected.
- **Balanced scheduler** kept as the default; `--scheduler-policy throughput` was slower (C1 88.8 vs 93.8–95.9 baseline).
- **GPU clock lock:** both hosts run a root unit with `nvidia-smi -lgc 3003,3003` and `boost-slider --vboost 4`; measured clocks under load rose from ~2,184 MHz to ~2,500–2,528 MHz (3,003 is requested, not held). The clock and NVFP4-head changes were not isolated from each other.
- **No GPU KV codec (`--no-gpu-kv-codec`)**: frees 8 of the 48 GB10 SMs for model work; KV cache still exists, just without the GPU codec kernels.
- **Tensor-parallel TP=2 across two DGX Spark GB10 hosts** over a direct ConnectX-7 RoCE ring (`--roce-ring`), one rank per host. This is what provides the 1,048,576-token context and 16 request slots.
- **Ahead-of-time compiled core:** 60 CUDA graphs, 1,164 kernels in 974 modules (validated Core 0036), 36.39 GiB loaded, 71.92 GiB cache budget.
- **Capacity:** 16 concurrent slots, 1,048,576-token context per request, 186,678 KV pages = 23,894,784 tokens per rank, 3,749 snapshot slots, MTP-3; Pixtral vision (BF16) enabled; `--memory-limit -8G` leaves an 8 GiB reserve.
- **Engine defaults active in the validated export plan:** stream overlap on, context-parallel size 2, 128 prefix-cache states, image concurrency 4, autotune effort `default` (kernels selected and cached during export). These were not separately ablated; switching them is not part of the measured recipe.
- **Operational surface:** signed development core, `--offline --no-advertise` serving, OpenAI-compatible `/v1/chat/completions`, `/v1/models`, `/v1/tokenize`, `/metrics` and `/v1/cache/reset`; tool calling and Pixtral image inputs passed the smoke suite.
- **Validated quantization flags:** `--gdp-quantization mxfp8`, `--draft-head-quantization nvfp4`, plus the three core/recipe patches in `patches/` (export window, publisher fallback, NVFP4 loader/target-head/dual weights).
- **Rejected on measurement** (not active): all-dense NVFP4 (C1 124.9 but prefill −40.1 % at 8k), `--native-dense-activations`, `--autotune-effort audit`, fixed MTP width 4, adaptive alpha 0.8/1.2, MXFP8 target head, throughput scheduler, MTP-1/2/4. Evidence: [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Prerequisites

**Hardware (the validated minimum)**
- **2× NVIDIA DGX Spark with GB10** (`sm_121`), **121 GiB unified memory each**, **20 CPU cores each**. One rank per host; the single-Spark path from the model card is a different vLLM recipe and was not tested here.
- Both hosts connected by **direct ConnectX-7 RoCE**, both ports up (`ibdev2netdev`), started with `--roce-ring`.
- **Free disk:** the checkpoint is 57.19 GB / 53.26 GiB; the validated core took about 61 GiB on rank 0 and 31 GiB on rank 1; add source checkouts, build output, venv and kernel cache. Plan at least **150 GiB free per host** (more is safer).
- Hosts otherwise idle during export and measurement; no competing GPU/unified-memory workload.

**Software / build**
- Ubuntu 24.04.5 LTS, kernel `7.0.0-1027-nvidia` (aarch64), NVIDIA driver **580.196.07**, system CUDA compiler **13.0** (`cuda_13.0.r13.0`), Python **3.12.16**, PyTorch **2.14.1+cu132** (CUDA 13.2 wheel; distinct from system nvcc 13.0).
- Rust/Cargo **1.100.1**, uv **0.14.0**, protoc **37.1** (with includes), ninja 1.13.2, a C/C++/CUDA build toolchain, OpenSSL development headers, liburing development/runtime libraries, Python 3.12 headers, and FlashInfer's submodules (`git submodule update --init --recursive`). Exact package snapshot: `deploy/requirements.lock` (reference only).
- The three pinned source states in `docs/DEPLOYMENT.md`; the core commit is bundled in `vendor/hyperflare-inference-434b732f.bundle` because GitHub no longer serves it. Use the same checkout state on both hosts, otherwise export rejects `source identity differs`.
- Systemd user units (with lingering enabled); root access for the optional GPU clock unit. Ports: export rendezvous **29630**, serving rendezvous **29800**, HTTP API **8000** (bind privately; no API authentication by default).
- **Secrets, not in Git:** byte-identical `~/.config/flare/rendezvous.token` on both hosts (mode 0600); public `development-publisher.json` on both hosts plus signer approval on both (the shipped units pass the approval flags). Never copy the private signing key into a repo.
- Network access once for the Hugging Face checkpoint, recipes and FlashInfer checkouts; the checkpoint is **public** (not gated at 25.12.) but under the **Mistral 5 Ecosystem Open-Weight License** — review it before use/redistribution.
- Model download: `hf download elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark --revision 1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465`; then copy `deploy/checkpoint-config.json` to the model directory (the Hub repo has no root `config.json`).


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
| [`experiments/quality_study/REPORT.md`](experiments/quality_study/REPORT.md) | 26.12. quality study: PPL, full-vocabulary KL, task evals, staged attribution |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | Known failure modes and their fixes |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | Terms: NVFP4/MXFP8, GDP, MTP, core, page, snapshot slot |
| [`docs/LICENSES.md`](docs/LICENSES.md) | Licenses, attributions, what is not redistributed |
| [`patches/`](patches/) | Tested patch bundles for the pinned commits |
| [`deploy/`](deploy/) | systemd user templates and env example |
| [`scripts/`](scripts/) | Patch applier, benchmark, quality and vision suites |
| [`benchmark/`](benchmark/) | Measurement JSONs, poster source and images |
| [`CHANGELOG.md`](CHANGELOG.md) | State history from 24.12. to 25.12.2026 |

## Known limits

- The 26.12. quality study adds PPL and full-vocabulary KL against the official FP8/MXFP4 checkpoint, plus 4-sample task evals; see [its report](experiments/quality_study/REPORT.md). There is still **no BF16-master comparison** (none is published), the measured slices are small, and tasks are at ceiling for code/long-context. Treat these as quality evidence, not a complete quality audit.
- A 1M-target needle passed in the 25.12. recheck (952,244 actual prompt tokens, needle mid-context); the earlier ~30,344-token needle also passes. No long-running soak test yet.
- The 10-run C1 mean is 118.3 tok/s; a single fresh-service run reached 122.9 tok/s. The first 1k prefill after a restart was 4,323 tok/s while four repeats gave a median of 5,497 tok/s. Report medians/series, not peaks.
- The target head NVFP4 and GPU clock lock were introduced in the same core; their individual contributions were not isolated.
- The dual-weight decode copies are a second quantization (MXFP8 → NVFP4), not the native checkpoint weights.
- This is a lab-validated single deployment, not a production-hardened cluster or an upstream-supported configuration.

## License

Original material in this repository is available under the Apache License 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md)). The model checkpoint and weights are not included and remain under the **Mistral 5 Ecosystem Open-Weight License**. Hyperflare, recipes and FlashInfer are Apache-2.0; euroKitty is MIT + NO CLAUDE. See [`docs/LICENSES.md`](docs/LICENSES.md).

Not affiliated with Mistral AI, NVIDIA, abliter8.ai or the model publisher. Names are used for attribution.
