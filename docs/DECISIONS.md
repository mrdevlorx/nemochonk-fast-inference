# Decisions and rejected paths

This is the engineering log behind the current recipe. Every item links a decision to the measurement that drove it. The main acceptance rule for the final round was: **C1 decode ≥110 tok/s with at most 5 % prefill regression** relative to the previous core, plus the quality and vision smoke gates.

## D1 — Hardware and topology: two DGX Spark nodes, TP=2

**Chosen:** two GB10 Spark nodes (luna rank 0, anna rank 1), one rank per host, direct ConnectX-7 RoCE with `--roce-ring`.

**Why:** the target service is 1,048,576-token context with 16 slots, vision and MTP-3. That needs both nodes' unified memory and the TP=2 weight split. With Core 0036 the service reports about 23.9M KV tokens per rank, 16 slots and 1M context per request.

**Not chosen:** single-GB10 serving. The checkpoint's model card documents a single-Spark vLLM/Humming recipe (262,144 context, 8 slots, MTP-2). It is a separate path and was not benchmarked in this work. No performance comparison against it is claimed.

## D2 — Model: the NVFP4-Spark repack of NemoChonk Nano 95B-A7B

**Chosen:** `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` @`1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465`, a third-party NVFP4 repack of [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

**Why:** it keeps the 512 routed experts in native MXFP4, keeps Pixtral BF16, and compresses the dense trunk and `lm_head` to NVFP4. The model card reports 57.19 GB / 53.26 GiB vs 58.94 GiB source; that is the checkpoint we have measured. The base-model path would need a different loader/quantisation recipe and was not evaluated here.

**Cost:** its dense weights are NVFP4 in storage, while Hyperflare's qualified dense path is MXFP8; that mismatch produced the loader patch in this repo.

## D3 — Engine: Hyperflare with pinned recipes/b12x

**Chosen:** Hyperflare inference at `434b732f…` (v0.7.11-10), recipes at `9c9d4860…`, FlashInfer at `89f68c22…` (all from the `abliter8-ai` forks).

**Why:** it has Blackwell block-scaled GEMM kernels, MTP draft/verify, Pixtral vision, two-host TP2 with RoCE ring, and a core export step that compiles CUDA graphs ahead of time. The model card's vLLM path is single-node and has a different feature envelope.

**Note:** no head-to-head throughput comparison between Hyperflare and vLLM was performed. The choice is a stack decision, not a universal performance claim.

## D4 — Prefill chunk: 8192 instead of 4096

**Chosen:** `--prefill-chunk-size 8192`.

**Evidence (24.12., Core 1550 vs Core 1524):** 8k prompt +9.3 % prefill; ≥32k +2–3 %; 1M +1.2 %; 1k −2.7 % (within noise). Decode was in its noise band (C1 98.3 vs 94.9; C2/C8 lower in that run). With no reliable decode loss, the prefill gain decided it. See [`BENCHMARKING.md`](BENCHMARKING.md#historical-runs).

## D5 — Target `lm_head`: back to NVFP4 (Core 2310)

**Chosen:** after deriving the draft head from BF16, quantise the target head again with `nvfp4_draft_head(lm_head.contiguous(), rows_per_chunk=1024)`.

**Why:** the 262,144 × 3,072 head was loaded as BF16 — about 805 MB per rank — and read in every decode/verify step. The NVFP4 version halves the bytes. Combined with the GPU clock lock this moved C1 98.3 → 103.1, C16 512.0 → 535.2 tok/s; prefill stayed at or slightly above the previous level. Target logits are now NVFP4, not BF16.

**Caveat:** the head and clock changes entered the same core (2310); their individual throughput contributions were not isolated. The 26.12. quality study now supplies full-vocab KL and PPL against the official base; head-only comparisons vs the bare single-head stage remain small (see [`experiments/quality_study/REPORT.md`](../experiments/quality_study/REPORT.md)).

## D6 — GPU clock persistence

**Chosen:** a root unit on both hosts runs `nvidia-smi -lgc 3003,3003` and `nvidia-smi boost-slider --vboost 4`; enabled at boot.

**Measured:** clocks under load rise from ≈2,184 MHz to ≈2,500–2,528 MHz. The 3003 request is not held; `boost-slider` has no isolated measurable effect. No power or thermal throttling was observed. The lock was introduced together with the target-head change, so its separate contribution is unknown. The unit is optional for correctness.

## D7 — MTP depth 3 with adaptive verification

**Chosen:** `--mtp-draft-tokens 3`, adaptive verification width.

**Evidence:** MTP-4 gave C1 86.2; MTP-2 gave C16 513.1; MTP-1 gave C16 489.7 on the chunk4096 core. MTP-1 had 73–74 % acceptance but lower throughput. A fixed width 4 on the Core-2310 baseline gave C1 99.5. All were rejected; depth 3 stayed.

## D8 — Scheduler: balanced

**Chosen:** default scheduler policy `balanced`.

**Evidence:** `throughput` gave C1 88.8 vs a 93.8–95.9 baseline in tuning, and C16 503.8 vs 522.0 on the chunk4096 core. Rejected.

## D9 — Decode-only NVFP4 weights (Core 0036, the winning change)

**Chosen:** two weight sets in the loaded model. Prefill uses the existing MXFP8 weights; Decode and Verify use NVFP4 copies of the dense block projections built with `nvfp4_draft_projection(...)` (MXFP8 → NVFP4).

**Why not all-NVFP4 dense?** Core `…0008` put every dense block weight in NVFP4 and got **C1 124.9 tok/s**, but prefill collapsed to 4.179 / 5.105 / 4.760 / 4.292 / 4.400 / 3.798 tok/s at 8k / 32k / 131k / 262k / 524k / 1M — **−40.1 % at 8k**, up to −34.2 %. This violated the 5 % prefill rule, so the core was rolled back.

**Dual-weight result:** C1 114.3 / C2 193.9 / C4 280.2 / C8 399.0 / C16 554.9 tok/s in the 2-round series; C1 mean over 10 runs **118.3** (median 119.9, range 104.0–128.2). A fresh-service run on 25.12. gave C1 122.9 and C16 558.6. Prefill: 5.497 (median of four repeats) / 6.864 / 7.143 / 6.889 / 6.470 / 5.639 / 4.625 tok/s — **max −2.9 %** vs Core 2310 (within the 5 % rule).

**Cost:** +0.74 GiB loaded, −1.1 % KV tokens vs 2310; decode copies are a second quantisation MXFP8→NVFP4. See [`BENCHMARKING.md`](BENCHMARKING.md) for all tables and the variability notes.

## D10 — Other rejected levers

| Lever | Measurement | Verdict |
| --- | ---: | --- |
| `--native-dense-activations` | C1 89.1 vs baseline ~94 | rejected |
| `--autotune-effort audit` | C1 93.1 vs baseline 93.8–95.9 | rejected |
| adaptive alpha 0.8 / 1.2 | C1 93.9 / 93.0; alpha 0.8 later 102–106 on Core 2310 | rejected |
| fixed MTP width 4 (`--no-mtp-adaptive-verification`) | C1 99.5 on Core 2310 | rejected |
| MXFP8 target head (intermediate Core 2258) | no C1 gain; more prefill jitter | rejected; NVFP4 head kept |
| `--scheduler-policy throughput` | C1 88.8; C16 503.8 vs 522.0 | rejected |
| `--mtp-draft-tokens 1 / 2 / 4` | C16 489.7 / 513.1; C1 86.2 | rejected |

No rejected candidate was folded into the active core. `--native-dense-activations` was only tested on the MXFP8 core, not combined with dual weights.

## D11 — Gates and rollback

- Before a candidate is called a winner: full decode C1–C16 with at least 2 rounds, C1 comparisons with ≥4 runs, prefill at all seven lengths with `cache_n=0`, quality 6/6 and vision 7/7.
- No deleting a predecessor core or its recipe backup before the new core is validated. Old cores stay in the cache; rollback is a ref-file edit + restart.
- A measurement that is not reproducible in its own series is not evidence. Single-run spikes are reported as spikes, not as levels.
- The 5 % prefill budget was an explicit acceptance gate for this project. A faster decode at the cost of prefill is not a win.

## D12 — Retain NVFP4 target head after preregistered confirmation (27.12.2026)

**Chosen:** keep NVFP4 as the target `lm_head`. The dual NVFP4-Spark + MXFP8 target-head core was built and measured (`202612270540` / `202612270543`), but does not replace NVFP4 `0036/0037`.

**Evidence:** frozen protocol [`experiments/quality_proof/prereg/confirmatory.md`](../experiments/quality_proof/prereg/confirmatory.md), report [`experiments/quality_proof/REPORT.md`](../experiments/quality_proof/REPORT.md). Independent 8,192-token held-out PPL: NVFP4 3.47387 vs MXFP8 3.46027 (ratio 0.99609, 95 % CI 0.99097–1.00119). BFCL-simple 400 tasks × 3 seeds: 92.333 % vs 92.167 % (−0.167 pp, CI −1.250…+0.833). Code/math guard −0.476 pp (CI −1.429…+0.476). The predefined superiority rule required a BFCL gain ≥ +2.0 pp with the interval above zero and was not met; non-inferiority passed, so the tie-break retains lower-byte NVFP4. The task bank on official TP1 shows no detectable BFCL deficit; the PPL gap remains.

**Scope:** the same larger corpus gives official TP1 PPL 3.30216, so NVFP4 and MXFP8 heads are +5.20 % and +4.79 % PPL vs official. This decision does not validate the quantized stack against official quality. Raw engine-level logits were captured for 24 prompts × three variants in a diagnostic single-host graph-replay path; scope and limitations are in the proof report. No throughput test of the MXFP8 head was needed because the quality gate failed.

## D13 — Serve in Docker containers on both Sparks (29.12.2026)

**Chosen:** one Docker container per TP2 rank, with the validated `flare` binary baked into an Ubuntu 24.04 runtime image and host core/config directories bind-mounted. Host systemd user serving units are disabled; the GPU-clock root unit remains. Build/run details: [`deploy/docker/README.md`](../deploy/docker/README.md); migration evidence: [`experiments/container_runtime_20261229/REPORT.md`](../experiments/container_runtime_20261229/REPORT.md).

**Why:** the serving stack is isolated in a container on both luna and anna. The container uses `--network host`, `--gpus all`, `/dev/infiniband`, `IPC_LOCK`/memlock, UID 1000 and read-write mounts for the host core cache and Flare config. No model weights are copied into the image.

**Verified:** both containers passed `/health` 200, model-ID and chat checks. A full reboot of both nodes auto-started both containers under `--restart unless-stopped`, and `/health` returned 200. The unattended 29.12. apt upgrade had advanced kernel/userspace NVIDIA libraries ahead of the running boot; both hosts were rebooted to `7.0.0-1028-nvidia` and driver `580.196.11`, which also restored host `nvidia-smi` and GPU Docker injection. A full throughput benchmark has not yet been repeated after the driver/container change.

## Open questions (do not hide)

1. The 27.12. proof measured an independent 8,192-token held-out corpus: official TP1 PPL 3.30216, current NVFP4-head 3.47387 (+5.20 %), MXFP8-head 3.46027 (+4.79 %). The prior smaller study had a 3.25 % PPL gap for the current core. The quantized stack still has a real quality gap to the official FP8/MXFP4 checkpoint; no BF16 master is available, the corpus is still narrow, raw engine logits cover only 24 diagnostic prompts, the BFCL protocol is local rather than the official harness, and task accuracy is high enough to limit power. See [`experiments/quality_proof/REPORT.md`](../experiments/quality_proof/REPORT.md).
2. A 1M-target needle passed on 25.12. 10:45 (952,244 actual prompt tokens, needle mid-context). There is no multi-depth 1M sweep and no general long-context qualitative evaluation beyond that.
3. No long soak or 16-slot stress test; no long-running reliability data.
4. Head NVFP4 and GPU clock lock were not isolated; a new run with one change at a time would be needed for attribution.
5. The clock unit is enabled but a reboot persistence test was not recorded.
6. Dual weights are built only when MTP is active. Running with MTP off leaves decode on the MXFP8 weights.
