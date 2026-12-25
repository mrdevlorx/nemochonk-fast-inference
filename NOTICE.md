# NOTICE

This repository contains a reproducible recipe for serving
`elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` with Hyperflare TP=2 on
two NVIDIA DGX Spark nodes. It contains no model weights and no compiled engine
binaries. It does include an Apache-2.0 source snapshot of the pinned core as
`vendor/hyperflare-inference-434b732f.bundle` (see `vendor/README.md`).

## Third-party code and models

The patch files and documentation are based on or are intended to be applied to:

- **Hyperflare Inference / Flare** — Copyright (c) 2026 NVIDIA CORPORATION &
  AFFILIATES and Flare community contributors — Apache License 2.0.
  Upstream: https://github.com/NVIDIA/hyperflare-inference
  · used fork: https://github.com/abliter8-ai/hyperflare-inference
  · pinned commit `434b732f30e3522d6c27b844be1b2cf6b7d83f1a` (source snapshot
  included at `vendor/hyperflare-inference-434b732f.bundle`; the commit was no
  longer reachable from GitHub on 2026-12-25).
- **hyperflare-recipes** — Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES —
  Apache License 2.0. Upstream: https://github.com/local-inference-lab/hyperflare-recipes
  · used fork: https://github.com/abliter8-ai/hyperflare-recipes
  · pinned commit `9c9d48606eda60b89e3028c3be4ac2c8b91a5818`.
- **FlashInfer / b12x** — Apache License 2.0. Used fork:
  https://github.com/abliter8-ai/flashinfer · pinned commit
  `89f68c22b6bbf1ef986ac054f59608c49f16ede2`.
- **euroKitty** — Copyright (c) 2026 abliter8.ai — MIT + NO CLAUDE License
  (`MITNC-1.0`). https://github.com/abliter8-ai/euroKitty — the original lab
  installer; optional for rebuilding from this repository.
- **NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark** —
  https://huggingface.co/elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark
  @`1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465` — Mistral 5 Ecosystem
  Open-Weight License; derivative of
  https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview.
  The weights are **not** redistributed here; obtain them from the publisher
  and follow the license in the checkpoint's `LICENSE.md`.
- The checkpoint's bundled `spark-recipe/` (vLLM/Humming evaluation path) is
  referenced but not used or redistributed here.

Our patches modify the listed Apache-2.0 files. The original copyright and
license notices of those projects remain in force. See `LICENSE`,
`docs/LICENSES.md`, and the upstream `LICENSE`/`NOTICE` files for details.

This is an independent lab recipe and is not affiliated with or endorsed by
Mistral AI, NVIDIA, abliter8.ai or the model publisher.
