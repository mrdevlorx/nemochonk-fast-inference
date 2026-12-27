# Recipe: NVFP4 dense weights for Hyperflare

This is what the three patches change and why. The short version: Hyperflare's existing Mistral-5 recipe expects BF16/MXFP8 dense projections, while `NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` stores the dense trunk as NVFP4. We add an NVFP4 loader path, a second NVFP4 weight set for decode/verify, and a target-`lm_head` NVFP4 path; the prefill path stays on the existing MXFP8 kernels.

## Source checkpoint

| Field | Value |
| --- | --- |
| HF repo | [`elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`](https://huggingface.co/elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark) |
| Revision | `1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465` |
| Base model | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Format | four consolidated shards, 57.19 GB (53.26 GiB) |
| Layer pattern | Mistral-5: GDP linear attention, sparse MQA, dense FFN and latent MoE (512 routed experts, 10 per token, shared expert) |
| Vision | Pixtral image encoder, BF16 |
| Quantization | dense trunk and `lm_head` NVFP4; routed experts native MXFP4; embeddings and vision BF16; MTP layers original formats (`mtp_linear` BF16) |

The checkpoint is a third-party NVFP4 repack of Mistral's base model; its model card names the [built-in vLLM `spark-recipe`](https://huggingface.co/elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark) for single-GB10, 262,144-token, MTP-2 serving. That vLLM path is **not** this recipe.

## Patch 1: export device window

`patches/0001-core-storage-high-window.patch` touches `ignition/preparation/core_storage.py`. If `FLARE_DEVICE_WINDOW_HIGH=1`, it passes `device_window=(1 << 44, 1 << 40)` to the allocator.

The initial two-host export failed on rank 1 with an external allocation above 16 TiB (`44-bit virtual address limit`, device `external-0`). The environment variable is needed on **both** export ranks. Without it, behaviour is unchanged. The serving units do not set the variable.

## Patch 2: publisher metadata fallback

`patches/0003-core-publisher-checkpoint-fallback.patch` touches `ignition/cli/serve.py`. The generic publisher-license path calls `inspect_indexed_checkpoint(assets)` and accepts only `FileNotFoundError`. The NVFP4-Spark checkpoint contains an unindexed `mtp_linear.qscale_weight` in shard 1, so that generic inspector raises a `CheckpointError` (`ValueError`) during **Export native cores**, after graph capture has already finished. The patch catches that `ValueError` in the *publisher metadata* lookup and uses the assets directory for the license; the recipe loader still exempts exactly that one tensor (patch 3). No other validation is relaxed. This was required in the clean-room test of 25.12.; the earlier lab checkout already had the uncommitted change, which is why the first export attempt succeeded there.

## Patch 3: Mistral-5 recipe changes

`patches/0002-recipes-mistral5-nvfp4-dual.patch` is a merged patch against recipes commit `9c9d48606eda60b89e3028c3be4ac2c8b91a5818`. It touches:

| File | Changes |
| --- | --- |
| `recipes/mistral5/config.py` | `dense_nvfp4` schema, `uses_dense_nvfp4()`, `_add_nvfp4_linear_spec()`, spec routing for the dense modules |
| `recipes/mistral5/weights.py` | `_load_dense_nvfp4_as_bf16_group()`, BF16/MXFP8 loader branches, target-`lm_head` NVFP4 |
| `recipes/mistral5/recipe.py` | special device/draft accounting for the Nano layout |
| `recipes/mistral5/bootstrap.py` | `_nvfp4_decode_weights()`, host-allocator fix, using the decode weight set in decode and verify decoders |
| `recipes/mistral5/decoder.py` | strict MXFP8 type check |
| `recipes/mistral5/gdp.py` | strict MXFP8 type check for `wo` |

### `dense_nvfp4` in the schema

The checkpoint's `params.json` marks `dense_nvfp4: true`. The config layer adds:

- `QuantizationConfig.dense_nvfp4` and optional dense-NVFP4 exclude prefixes;
- `uses_dense_nvfp4(prefix)`: true for the checkpoint's dense prefixes unless excluded. Vision prefixes, `patch_merger.`, `mm_embeddings.`, `mtp_layers.`, `mtp_linear` and `tok_embeddings.` are kept out;
- `_add_nvfp4_linear_spec()`: expects the three tensors below.

| Tensor | dtype | Shape |
| --- | --- | --- |
| `prefix.weight` | `uint8` (two E2M1 values per byte, low nibble first) | `(out_dim, in_dim // 2)` |
| `prefix.weight_scale` | `float8_e4m3fn` | `(out_dim, in_dim // 16)` |
| `prefix.weight_global_scale` | `float32` | scalar `()`, positive and finite |

A mixed fused group (NVFP4 plus BF16/MXFP8 prefixes) is rejected. `mtp_linear` is a special BF16 case: the checkpoint left `mtp_linear.qscale_weight` in shard 1 but omitted it from the index. The loader allows exactly that named orphan and keeps rejecting any other unindexed tensor.

### Decode dense NVFP4 to BF16

`_load_dense_nvfp4_as_bf16_group()` decodes a fused projection group into BF16:

```text
decoded = value * block_scale / global_scale
```

- `value`: E2M1 lookup table (`0, 0.5, 1, 1.5, 2, 3, 4, 6`, and negations), low nibble first.
- `block_scale`: E4M3 one per 16 input values, repeated to the logical width.
- `global_scale`: FP32 scalar per prefix.
- Work is chunked in 1024-row blocks; raw/float temporaries are released between chunks. This bounds the temporary storage for the 262k-row `lm_head`.

### Repack to MXFP8 (prefill path)

For attention, dense-FFN and shared-expert projections, `load_mxfp8_linear_group()` decodes to a temporary BF16 stage and calls the existing `quantize_bf16_linear_as_mxfp8()` packing. The result is an `MXFP8LinearWeight`, exactly the type the existing b12x kernels expect. GDP uses the existing `--gdp-quantization mxfp8` path.

That is a **second quantization**: NVFP4 checkpoint → BF16 → MXFP8. It does not recover the original BF16 precision. This was the original working path (Core 1550) and remains the prefill weight set in the final core.

### Target `lm_head`

`load_lm_head` originally returned a BF16 head (about 805 MB per rank). The target head is read at every decode/verify step, so this was the biggest single decode bottleneck. The patch adds, after the draft head has been derived (the draft head still has to be derived from the BF16 shard):

```python
if manifest.config.dense_nvfp4_enabled:
    from hyperflare_recipes.components.vocabulary import nvfp4_draft_head
    lm_head = nvfp4_draft_head(lm_head.contiguous(), rows_per_chunk=1024)
```

Target logits/verification now use NVFP4. This was introduced in Core 2310 together with the GPU clock lock. The 26.12. [quality study](../experiments/quality_study/REPORT.md) measures full-vocab KL and PPL: the single-weight head-only change 2258→2310 is small (symmetric KL 0.0150 nats, PPL −0.14 %), as is 0036 vs 1943 (0.0095 nats, PPL −0.25 %). Core 2258 was the MXFP8-target-head stage, not BF16 (erratum 27.12.). The larger 0.143–0.173 nats gap vs the official base is already present at the single-weight Spark stage. The 27.12. [preregistered proof](../experiments/quality_proof/REPORT.md) built the missing dual-weight + MXFP8-head core: it passed non-inferiority but not the frozen superiority gate, so NVFP4 remains the default. Its larger 8,192-token corpus also finds a 4.8–5.2 % PPL gap vs official TP1. See the reports for limits; the six smoke and seven vision gates alone remain insufficient.

### Dual weights for decode/verify

`_nvfp4_decode_weights(weights)` builds a new `Mistral5Weights` via `dataclasses.replace()`, with a `converted` cache keyed by `id(weight)`. It only converts block projections that are `MXFP8LinearWeight`:

- GDP: `wqkv_gate`, `wo`
- sparse MQA: `qkv_proj`, `wo`; indexer `wq_b`
- dense FFN: `w1`, `w2`
- MoE shared experts: `w1`, `w2`

`nvfp4_draft_projection(weight, rows_per_chunk=1024)` does an MXFP8 → NVFP4 quantisation. The original `weights` object stays intact for prefill. `prepare_rank()` then passes:

- prefill decoders → `weights` (MXFP8);
- decode decoders → `decode_weights` (NVFP4);
- `_SpeculativeContext` → `decode_weights`, so its Verify decoder (`ctx.weights`) also uses NVFP4.

The patch is active only if `model_cfg.dense_nvfp4_enabled` and `config.mtp`. With MTP off, `decode_weights = weights`.

The strict type checks are load-bearing: `decoder.py:_is_mxfp8_weight()` and `gdp.py:wo_is_quantized` previously used “not a Tensor”. With NVFP4 copies, that would route them into MXFP8 fused paths whose scratch assumptions do not hold. Both now require `isinstance(weight, MXFP8LinearWeight)`.

### Accounting for the Nano layout

The Mistral replacement hook normally scales device bytes by stored bytes. NVFP4-Spark's smaller stored weights would then under-estimate the runtime layout after the BF16/MXFP8 repack. `recipe.py` now detects `quantization.dense_nvfp4 is True` and `dim == _NANO_HIDDEN_SIZE` and uses `device_bytes=_NANO_DEVICE_BYTES` / `draft_bytes=_NANO_DRAFT_BYTES` from the qualified Nano layout. Without this, the plan over-commits memory before loading.

## Serving flags (validated state)

| Flag / setting | Value | Reason |
| --- | --- | --- |
| `--ranks 2`, `--gpus 0` on export | 1 GB10 per host | TP=2 across two hosts |
| `--roce-ring` | on | TP collectives over direct CX7 RoCE |
| `--no-gpu-kv-codec` | on | frees 8 of 48 SMs; only disables GPU KV compression |
| `--gdp-quantization mxfp8` | mxfp8 | GDP stays in the MXFP8 path |
| `--draft-head-quantization nvfp4` | nvfp4 | draft-head quantisation used by the recipe |
| `--prefill-chunk-size 8192` | 8192 | best prefill trade-off (vs 4096: 8k +9.3 %, ≥32k +2–3 %) |
| `--mtp-draft-tokens 3` | 3 | 1/2/4 were slower |
| `--max-concurrency 16` | 16 | request slots |
| `--memory-limit -8G` | 8 GiB reserve | leaves room for host/runtime |
| `--scheduler-policy` default | `balanced` | `throughput` was slower |
| token limit | 1,048,576 | native context; also confirmed by `/v1/models` |
| target `lm_head` | NVFP4 (Core 2310+) | 805 MB/rank BF16 head is read every step |
| GPU clock | `nvidia-smi -lgc 3003,3003`, `boost-slider --vboost 4` | real ~2,500 instead of ~2,184 MHz |

## What is not part of the patch

- No official upstream merge; these are pinned local patches. Re-apply them after changing upstream commits.
- No model weights, no tokens, no credentials.
- No change to the routed experts (native MXFP4) or Pixtral vision (BF16).
- No downstream training/fine-tuning, ablation or steering sidecar. The earlier EXL3 experiment with the uncensored sidecar is historical only and not part of this recipe.
