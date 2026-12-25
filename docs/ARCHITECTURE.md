# Architecture

## System overview

```mermaid
flowchart TB
    C[OpenAI-compatible client] --> R0[Rank 0: Flare HTTP :8000]
    R0 --> S[Flare runtime: scheduler, KV pool, HTTP]
    S --> P[Prefill decoder: MXFP8 dense weights]
    S --> D[Decode decoder: NVFP4 dense copies]
    S --> V[Verify decoder: NVFP4 dense copies]
    D --> T[Target lm_head NVFP4]
    V --> T
    R0 <--> |RoCE ring, TP collectives| R1[Rank 1: Flare worker]
```

- `nemochonk.service` on node A (luna) is rank 0, serving HTTP on `100.64.0.7:8000` in the lab.
- `nemochonk-rank1.service` on node B (anna) is rank 1. The two ranks exchange TP collectives over the direct ConnectX-7 RoCE fabric (`--roce-ring`).
- Both ranks serve one model ID: `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`.
- The runtime supports 16 concurrent requests, 1,048,576 tokens context per request, Pixtral vision, and MTP-3 speculative decoding.

## Model layout

NemoChonk-Nano-95B-A7B is a Mistral-5 hybrid MoE: 95.2B total parameters, 6.7B active, 512 routed experts with 10 routed per token, one shared expert per MoE block, plus GDP linear-attention, sparse-MQA and dense-FFN blocks. Pixtral vision is part of the text+image model.

The **NVFP4-Spark** checkpoint (revision `1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465`) changes the storage format:

| Component | Stored as | Loader/inference treatment |
| --- | --- | --- |
| 512 routed experts | native MXFP4 | kept as-is |
| Pixtral vision, embeddings, adapter | BF16 | untouched |
| MTP layers (incl. `mtp_linear`) | original mixed formats; `mtp_linear` BF16 | excluded from dense-NVFP4 handling |
| Dense trunk (321 prefixes) | NVFP4, group 16, E2M1 values, E4M3 block scales, FP32 global scale | NVFP4 → BF16 staging → MXFP8 for prefill; separate NVFP4 copies for decode/verify |
| Indexer `wq_b` | NVFP4 | same as dense trunk |
| Target `lm_head` (262,144 × 3,072) | NVFP4 | decoded for the draft head, then re-quantised to NVFP4 for the target (Core 2310+) |

The dense trunk covers GDP, sparse-MQA, dense-FFN, shared experts and the routed-expert input/output projections. It is **not** the routed experts themselves. See [`RECIPE.md`](RECIPE.md) for the schema and loader.

## Two weight sets: the key design

Hyperflare's dense kernels run MXFP8 for prefill. The NVFP4-Spark checkpoint is smaller because its dense trunk is NVFP4. The original loader bridged this by decoding dense NVFP4 to BF16 and re-packing it to MXFP8. That works, but decode is bandwidth-bound; a second, NVFP4 copy of the dense weights makes decode faster.

Core `gb10-tp2-202612250036` therefore builds **two block weight sets** in `prepare_rank()`:

| Decoder | Weight set | Created by |
| --- | --- | --- |
| Prefill | original MXFP8 weights | `Mistral5Weights.load()` |
| Decode | `decode_weights` with NVFP4 copies | `_nvfp4_decode_weights(weights)` |
| Verify (MTP target) | `decode_weights` via the speculative context | `_SpeculativeContext(decode_weights, …)` |

- `_nvfp4_decode_weights()` converts only the block-dense projection fields: GDP `wqkv_gate` and `wo`; sparse-MQA `qkv_proj`, `wo`, indexer `wq_b`; dense FFN `w1`, `w2`; MoE shared experts `w1`, `w2`.
- It uses `nvfp4_draft_projection(weight, rows_per_chunk=1024)` and accepts only `MXFP8LinearWeight`.
- `decoder.py:_is_mxfp8_weight()` and `gdp.py:wo_is_quantized` were changed to strict `isinstance(…, MXFP8LinearWeight)` checks. Without this, an NVFP4 copy would enter MXFP8 fused paths with incompatible buffers.
- The patch activates only when `model_cfg.dense_nvfp4_enabled` and `config.mtp` are true. With MTP off, `decode_weights == weights`.

The dual-weight path is a **second quantization** of the dense weights: checkpoint NVFP4 → BF16 → MXFP8 → decode NVFP4. This is why it must not be described as recovering the original BF16 precision. The numeric cost is measured only by smoke/vision tests (see limits).

## Prefill, decode and MTP

- Prefill processes the prompt in chunks of 8,192 tokens and writes the KV cache.
- Decode generates one token per step per lane. MTP-3 proposes up to three draft tokens (adaptive verification width); the target `Verify` decoder checks them and commits the accepted tokens. The draft head is separate from the target `lm_head`.
- With `--no-gpu-kv-codec`, GPU KV compression is disabled; this frees eight of the 48 GB10 SMs. KV cache pages are 128 tokens.
- Scheduler policy is the default `balanced`; the attempted `throughput` policy was slower in the tested configuration.
- `--max-concurrency 16`, `--memory-limit -8G` leave an 8 GiB reserve on the unified-memory hosts.

The target verification step reads the full 262,144-row vocabulary projection. Core 2310 moved the target `lm_head` from BF16 back to NVFP4 after deriving the draft head from the BF16 shard. See [`RECIPE.md`](RECIPE.md).

## State and memory

From the Core-0036 export/plan logs:

| Resource | Value |
| --- | ---: |
| CUDA graphs / kernels | 60 / 1,164 in 974 modules |
| Loaded weights | 36.39 GiB |
| Cache budget | 71.92 GiB |
| KV pages | 186,678 = 23,894,784 tokens (128 tokens/page) |
| Shared snapshot slots | 3,749 |
| Reserved GPU memory | 8 GiB |
| Context per request | 1,048,576 tokens |
| Request slots | 16 |

The KV budget is per rank/GPU as reported by the plan line. After one restart the plan reported 186,752 pages / 23,904,256 tokens. Use the live `/metrics` and `/v1/models` values as the authority for a particular process.

## Core refs and serving

The core lives under `~/.cache/flare/cores/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark/gb10-tp2-YYYYMMDDHHMM/`. A text file at `~/.cache/flare/cores/refs/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` selects the core by name on both hosts. Rollback is a ref edit + restart; see [`DEPLOYMENT.md`](DEPLOYMENT.md#8-benchmark-gates-and-rollback).

Recipe source is part of the export path; after export the service reads the compiled core and does not need the recipe checkout. A future export does.

## Engine

See [`ENGINE.md`](ENGINE.md) for the Hyperflare/Ignition split, b12x kernels and the consequence of the custom layout (MXFP8 prefill versus block-scaled NVFP4 copies).
