# Glossary

| Term | Meaning |
| --- | --- |
| **NVFP4** | 4-bit floating point (E2M1 values) with E4M3 scale per group of 16 values and an FP32 global scale per tensor/prefix. Used for the dense trunk and `lm_head` of this checkpoint. |
| **MXFP8** | 8-bit block-scaled float format with a power-of-two block scale (E8M0); the Hyperflare/b12x dense prefill path uses it. |
| **MXFP4** | Native 4-bit block-scaled expert format; the 512 routed experts stay in this format. |
| **E2M1 / E4M3** | Floating-point bit layouts: 1 sign / 2 exponent / 1 mantissa bit, and E4M3 block scales. |
| **Group 16 / block scale** | A shared scale per consecutive 16 NVFP4 input values (`weight_scale`, E4M3). |
| **Global scale** | FP32 scalar per prefix; the NVFP4 decoder computes `value * block_scale / global_scale`. |
| **Dense trunk** | Non-routed model weights: GDP, sparse-MQA, dense FFN, shared expert MLP and routed-expert down/up projections. It is separate from the routed-expert payloads. |
| **Routed experts** | 512 MoE feed-forward experts; top-10 routed per token; kept MXFP4. |
| **Shared expert** | The MLP in a MoE block that runs for every token. |
| **GDP** | Gated Delta Product linear-attention mixer used in Mistral-5 blocks (recurrent state, not ordinary KV-only). |
| **Sparse MQA** | Sparse multi-query attention mixer; some blocks also have a DSA light indexer (`wq_b`). |
| **MTP** | Multi-token prediction: a draft model proposes several tokens that the target verifies in one pass. Depth in the lab: 3. |
| **Draft head / target head** | The draft head is the MTP vocabulary projection, derived from the BF16 shard. The target head is the main `lm_head` (262,144 × 3,072), re-quantised to NVFP4 in Core 2310. |
| **Draft / verify decoder** | The MTP draft produces candidates; the target's verify decoder checks accepted tokens. In Core 0036 verify uses the NVFP4 decode-weight set. |
| **Acceptance rate** | Accepted draft tokens divided by all proposed draft tokens (`draft_n_accepted / draft_n`). |
| **Prefill** | Parallel processing of the prompt; compute-heavy; builds the KV/recurrent state. |
| **Decode** | Sequential generation, one token per lane per step; latency/bandwidth-bound. |
| **KV page / KV tokens** | KV cache is allocated in pages of 128 tokens. Core 0036 plans 186,678 pages = 23,894,784 tokens per rank. |
| **Snapshot slot** | Persistent conversation-state snapshot capacity; 3,749 slots on the current core. |
| **Core** | The exported, precompiled model artifact under `~/.cache/flare/cores/` containing weights, kernels, CUDA graphs and frontend metadata. `refs/<model>` selects it. |
| **Recipe** | Model-loading/preparation code in `hyperflare-recipes`, especially `recipes/mistral5`. The source of the model-specific weight layout and forward graph. |
| **Ignition** | Hyperflare's build-time Python tool that loads, tunes, compiles and signs a core. |
| **Helios / Flare runtime** | The Rust serving runtime (`flare`) that executes the core and exposes HTTP. |
| **b12x** | FlashInfer's Blackwell block-scaled GEMM/kernel framework (b12x experimental package) used by the recipes. |
| **Wall rate** | Completion tokens / total wall seconds of a decode wave; includes the prompt and HTTP overhead. |
| **Server rate** | Mean `timings.predicted_per_second` per request; decode only, no prompt/HTTP. |
| **Dual weights** | Core 0036's two weight sets: original MXFP8 dense weights for prefill and NVFP4 copies for decode/verify. |
| **Prefill gate** | The acceptance rule used for this work: no more than 5 % prefill regression when reaching ≥110 tok/s C1 decode. |
| **Reserved memory** | `--memory-limit -8G` leaves 8 GiB of unified memory outside Flare's budget. |
