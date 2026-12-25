# Inference engine

## What Hyperflare is

[Hyperflare](https://github.com/abliter8-ai/hyperflare-inference) (command `flare`, package `ignition`) is a local inference stack for NVIDIA SM103/SM120/SM121 GPUs. It is focused on long-context, tool-using and multi-turn workloads on compact Blackwell systems such as DGX Spark. The upstream README explicitly describes it as a focused engine for supported models, not a broad replacement for vLLM.

The split:

| Part | Language / stack | Role |
| --- | --- | --- |
| **Ignition** | Python 3.12, PyTorch, FlashInfer/b12x | loads and reshapes model weights, tunes kernels, compiles forwards, captures CUDA graphs, signs/packages the core |
| **Flare runtime** (`helios`) | Rust | serves the compiled core: HTTP, scheduling, KV/state management, RoCE collectives, MTP, snapshots |
| **b12x / FlashInfer** | CUDA/CuTe DSL Python/C++ kernels | block-scaled GEMM (MXFP8 / NVFP4 / MXFP4), quantizers, attention/mixer kernels |

Serving a prepared **core** does not need Python, PyTorch, Ignition or the CUDA compiler. `ignition export` is a build step and produces the core used by `flare run`. This is why a candidate recipe change is a new export, not a runtime flag flip.

Pinned checkouts used here:

- `abliter8-ai/hyperflare-inference` at `434b732f30e3522d6c27b844be1b2cf6b7d83f1a` (`v0.7.11-10-g434b732f`), a fork of `NVIDIA/hyperflare-inference`.
- `abliter8-ai/hyperflare-recipes` at `9c9d48606eda60b89e3028c3be4ac2c8b91a5818`, a fork of `local-inference-lab/hyperflare-recipes`.
- `abliter8-ai/flashinfer` at `89f68c22b6bbf1ef986ac054f59608c49f16ede2`, a fork of FlashInfer supporting the b12x extensions used by Hyperflare.

The lab was originally installed via [euroKitty](https://github.com/abliter8-ai/euroKitty) (MIT + NO CLAUDE License), but the recipe in this repo is the pinned Hyperflare checkout above, not an euroKitty-only feature.

## From checkpoint to core

1. **Recipe import.** `hyperflare-recipes` provides `Mistral5Weights`, `PreparedMistral5Decoder`, the Mistral-5 config and the bootstrapping logic for prefill/decode/speculative MTP phases.
2. **Load weights.** Our patch extends the Mistral-5 recipe for the `dense_nvfp4` format, builds the MXFP8 prefill set and the NVFP4 decode/verify set, and quantizes the target head. Details are in [`RECIPE.md`](RECIPE.md).
3. **Prepare/tune.** `ignition export` runs the model preparation: it places weights on both ranks, sizes KV/MTP/scratch buffers, compiles forward paths and tunes block-scaled GEMM kernels. The build therefore needs enough host RAM and a quiet GPU. On the lab setup this took minutes and was the main cost of trying a new recipe.
4. **Capture and sign.** Forward paths are captured into CUDA graphs and the core is signed. Without production signing settings, Ignition creates a local development signer in `~/.config/flare/development-publisher.json`; signing is mandatory (there is no unsigned mode).
5. **Serve.** `flare run` loads the core; the scheduler admits requests into 16 slots, manages the KV pages and snapshot slots, and serves the OpenAI-compatible API.

Core artifacts live under `~/.cache/flare/cores/models/<model>/<core-name>/`; the `refs/<model>` text file selects the active core. The core contains compiled weights/kernels/graphs and frontend metadata. The recipe checkout is not needed for serving, but is required for a new export.

## The features this recipe actually uses

| Feature | Lab setting | Notes |
| --- | --- | --- |
| Multi-host TP=2 | `--tensor-parallel 2 --roce-ring` | one rank per GB10 host; rank 0 serves HTTP |
| Blackwell block-scaled kernels | MXFP8 dense prefill, MXFP4 routed experts, NVFP4 decode dense copies | b12x kernels; requires our strict weight-type checks |
| Long context | 1,048,576 tokens per request | remains possible with 16 slots and the 23.9M-token KV pool |
| KV pages / snapshots | 128-token pages, 3,749 shared snapshot slots | page arithmetic: 186,678 × 128 = 23,894,784 tokens |
| MTP speculative decoding | depth 3, adaptive width | draft + target verify; acceptance is measured |
| Pixtral vision | BF16 encoder, text+image input | model card and serving config enable vision |
| Prefix cache | `/v1/cache/reset` used before each benchmark prefill | benchmark uses `cache_n=0` |
| Offline serving | `--offline --no-advertise` | no HF update check; do not expose mDNS |
| GPU KV codec | off (`--no-gpu-kv-codec`) | frees 8 SMs; only disables GPU KV compression |
| Memory limit | `--memory-limit -8G` | leaves 8 GiB of unified memory free |
| Scheduling | default `balanced` | `throughput` tested slower |

The model's hybrid layers map to the Mistral-5 recipe as:

- **GDP blocks** (gated delta product linear attention) use MXFP8 weights in prefill; their `wqkv_gate`/`wo` get NVFP4 copies for decode. GDP state is part of the non-KV recurrent state managed by the runtime.
- **Sparse-MQA blocks** use `qkv_proj`/`wo` with NVFP4 copies for decode; the optional DSA indexer `wq_b` is converted as well.
- **Dense FFN and shared expert MLPs** get NVFP4 copies for decode.
- **512 routed experts** stay in their native MXFP4 representation and are not touched by the dense loader or the dual-weight conversion.
- **MTP drafter** and Pixtral vision stay at their checkpoint precision.

The exact flags, patches and file names are in [`DEPLOYMENT.md`](DEPLOYMENT.md) and [`RECIPE.md`](RECIPE.md).

## HTTP surface used by the benchmarks

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` — used for decode and prefill measurements (`temperature=0` requested; this core clamps it to 1.0, see the validation report, `ignore_eos=true`; benchmark adds the non-standard `ignore_eos` boolean)
- `POST /v1/tokenize` — used to compute actual prompt token counts
- `POST /v1/cache/reset` — empties the prefix cache before each prefill point
- `GET /metrics` — Prometheus text; relevant counters include `flare_total_kv_pages`, `flare_total_kv_tokens`, `flare_snapshot_capacity`, `flare_speculative_draft_tokens` and `flare_active_requests`

Measurements and their definitions are in [`BENCHMARKING.md`](BENCHMARKING.md).

## Why the patch is in the recipe, not in the engine

The engine already has block-scaled NVFP4 and MXFP8 paths and b12x kernels. The mismatch is model-specific:

- this repack stores dense weights as NVFP4 and has no `qscale_weight` tensor for the MTP linear;
- its dense projections must be decoded into the existing MXFP8 layout before they can use the qualified prefill kernels;
- the decode/verify decoders need a second weight set of a different type;
- the 262k target `lm_head` needs its own NVFP4 path after draft-head derivation.

Putting this in `hyperflare-recipes` keeps the generic engine free of Mistral-5 layout assumptions. It also means our changes are **local, pinned forks** until and unless upstream accepts them. The repo documents the exact commits so the recipe is reproducible.

## What "core" version names mean

`gb10-tp2-YYYYMMDDHHMM` is the export timestamp, not a model or code version. Meaningful names of the lab cores:

| Core | Main difference |
| --- | --- |
| `gb10-tp2-202612241524` | chunk 4096 baseline |
| `gb10-tp2-202612241550` | chunk 8192, BF16 target head (24.12. baseline) |
| `gb10-tp2-202612242310` | NVFP4 target head + GPU clock lock |
| `gb10-tp2-202612250008` | all dense weights NVFP4 — rejected, prefill −40.1 % |
| `gb10-tp2-202612250036` | dual NVFP4 decode weights, MXFP8 prefill — active |

The core ref file selects one of these; see [`DEPLOYMENT.md`](DEPLOYMENT.md#8-benchmark-gates-and-rollback).
