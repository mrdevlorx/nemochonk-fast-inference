# Licenses and attribution

This repository **does not contain model weights or compiled engine binaries**. It contains documentation, measured results, scripts, configuration, patches against a pinned third-party engine checkout and one Apache-2.0 source snapshot (a Git bundle of the pinned Hyperflare core commit, `vendor/hyperflare-inference-434b732f.bundle`). Each upstream component keeps its own license.

## This repository

Original documentation, scripts and configuration: **Apache License 2.0** (`LICENSE`). Patches against Hyperflare and its recipes are derivative works of those Apache-2.0 projects; their upstream notices are reproduced below.

## Model checkpoint and base model

| Asset | License | Notes |
| --- | --- | --- |
| [`elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`](https://huggingface.co/elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark) @`1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465` | **Mistral 5 Ecosystem Open-Weight License** (`license: other`) | Third-party NVFP4-Preview derivative of the base model; not included in this repo. Check the model card and `LICENSE.md` in the checkpoint before redistribution or commercial use. |
| [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Mistral 5 Ecosystem Open-Weight License | Base model by Mistral AI (jointly pre-trained with NVIDIA through the Nemotron Coalition). Not included here. |

The model card notes that the license is a modified MIT license, permits modification/quantization/redistribution subject to attribution, and has a separate-agreement threshold for MaaS businesses or organizations over $1B annual revenue. It is not a general purpose “do anything” license; read the full text in the checkpoint's `LICENSE.md` yourself.

## Inference engine and recipes

| Project | Revision used | License | Link |
| --- | --- | --- | --- |
| Hyperflare inference / Flare | `434b732f30e3522d6c27b844be1b2cf6b7d83f1a` (`v0.7.11-10-g434b732f`) | Apache-2.0 | [abliter8-ai/hyperflare-inference](https://github.com/abliter8-ai/hyperflare-inference) · upstream [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) |
| hyperflare-recipes | `9c9d48606eda60b89e3028c3be4ac2c8b91a5818` | Apache-2.0 | [abliter8-ai/hyperflare-recipes](https://github.com/abliter8-ai/hyperflare-recipes) · upstream [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes) |
| FlashInfer (b12x fork) | `89f68c22b6bbf1ef986ac054f59608c49f16ede2` | Apache-2.0 | [abliter8-ai/flashinfer](https://github.com/abliter8-ai/flashinfer) · upstream [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) |
| euroKitty installer | `4df49ea34b946d228d809e1162017d1f1b5d66e4` (v0.1.0a6) | MIT + NO CLAUDE (`MITNC-1.0`) | [abliter8-ai/euroKitty](https://github.com/abliter8-ai/euroKitty) — optional; not required to rebuild from this repo |
| Model-card vLLM path (not used) | model-card revision | Apache-2.0 for its recipe files; upstream vLLM/Mistral fork licenses apply | [mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview), [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) |

The Hyperflare LICENSE/NOTICE also carries third-party notices for components such as FlashInfer/b12x. Those terms stay with the upstream projects; this document is a pointer, not a replacement for their license texts.

## What is *not* redistributed

- No `.safetensors`, `.gguf` or other model weights.
- No engine binaries, CUDA graph cores or compiled `.so` files.
- No API tokens, signing keys, rendezvous token files or other credentials.
- No full copy of the euroKitty or FlashInfer repositories. The three patch files are diffs against pinned commits. Exception: the pinned Hyperflare core source is included as a Git bundle under `vendor/` (Apache-2.0, its `LICENSE` is inside the tree) because that exact lab-local commit is no longer fetchable from GitHub. Recipes and FlashInfer are obtained from their pinned public commits.

## Models and trademarks

Mistral AI, NVIDIA, DGX Spark, GB10, Hyperflare, FlashInfer and euroKitty are names of their respective organizations/projects. This is an independent lab recipe and is not affiliated with or endorsed by them. The base model's model card and license remain authoritative for the model weights and their intended uses.
