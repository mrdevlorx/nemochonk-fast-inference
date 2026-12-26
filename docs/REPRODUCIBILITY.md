# Reproducibility

Audit date: **2026-12-25**. Question: can another pair of DGX Spark hosts reproduce the values in this repository from its contents?

**Short answer:** the repository pins the setup and the measurement procedure, but not a guarantee of identical throughput numbers. Another pair can rebuild the same state and should land in the same performance regime; exact values vary with run-to-run noise and machine state. The quality gates are pass/fail checks and were stable across the rechecks; they are not a complete quality audit.

## What is pinned

| Part | Pin |
| --- | --- |
| Checkpoint | `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` @ `1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465` |
| Hyperflare core | `434b732f30e3522d6c27b844be1b2cf6b7d83f1a` |
| Recipes | `9c9d48606eda60b89e3028c3be4ac2c8b91a5818` |
| FlashInfer | `89f68c22b6bbf1ef986ac054f59608c49f16ede2` |
| Python environment | 97 distributions recorded in `deploy/requirements.lock`; four are editable packages from the pinned checkouts |
| OS / driver / CUDA | Ubuntu 24.04.5, kernel `7.0.0-1027-nvidia`, driver `580.196.07`, system nvcc `cuda_13.0.r13.0`, Python 3.12.16, PyTorch `2.14.1+cu132` |
| Runtime | `deploy/nemochonk*.service`, flags in `docs/DEPLOYMENT.md`, GPU clock unit |
| Measurement | `scripts/nemochonk_bench.py` etc., exact command and protocol in `docs/BENCHMARKING.md`; raw JSON in `benchmark/` |

The four consolidated shard SHA-256 values in the lab checkout match the Hugging Face LFS object ids for revision `1be4fe54…`:

| File | SHA-256 |
| --- | --- |
| `consolidated-00001-of-00004.safetensors` | `b98ebdfbab9e1d4462bd3242d41e2c2ddf75895b685af63afa4e6f76c8f8b0d5` |
| `consolidated-00002-of-00004.safetensors` | `2ad7e994f8e0aa211a41b3637cd46bb3fb2edbee702c3868d7bd3b890cfc6376` |
| `consolidated-00003-of-00004.safetensors` | `a0db2c32aa9e735680c709b0d964cae120d71cc7f8274d4252df189228043c5c` |
| `consolidated-00004-of-00004.safetensors` | `231f8fc65477ab2d3bdc86fca42b3a22a3a1d449b804978385d0cb33a84c9544` |

**Extra lab metadata file:** the pinned Hub repository has no root `config.json`. The lab added a 56-byte `config.json` with `{"architectures":["NemoChonkForConditionalGeneration"]}`. Hyperflare's checkpoint resolver needs it (otherwise export fails with `has no readable config.json architecture`). It is supplied here as `deploy/checkpoint-config.json` and the download step in `docs/DEPLOYMENT.md` copies it into the checkpoint directory. This was the only extra file in the model directory used for the validated export.

When exporting a local directory, Ignition reports `revision` in its plan as `sha256(local_directory_path)[:40]`, not as the Hugging Face commit. The validated export shows `a76d5fca…` for the lab path; this is expected and not a revision mismatch.

**Core source availability:** on 2026-12-25 the original GitHub fork no longer serves commit `434b732f…` (`git fetch … 434b732f…` returns `not our ref`; GitHub API returns HTTP 422). The commit is lab-local work on top of upstream history; GitHub's current main is not a substitute. The exact source is therefore bundled as [`vendor/hyperflare-inference-434b732f.bundle`](../vendor/README.md) (Git bundle, 56 MiB, Apache-2.0). The clean-room test built from this bundle. Recipes `9c9d4860…` and FlashInfer `89f68c22…` were still fetchable and were cloned from GitHub.

## Checks actually performed on 2026-12-25

- Applied `patches/0002-recipes-mistral5-nvfp4-dual.patch` to a clean archive of recipes `9c9d4860…`; all six resulting Mistral-5 files have the same SHA-256 as the running lab checkout.
- The live source heads equal the three pinned commits above.
- Checked the config shim end to end at resolver level in a temporary metadata directory: without it the resolver reports `has no readable config.json architecture`; with the 56-byte shim it resolves alias `nemochonk-nano`.
- Compared all 14 files of the Hub revision `1be4fe54…`: the four shard SHA-256 values equal the LFS object ids (table above), and the other ten files (including `tekken.json`) match the pinned download. The model directory adds only the `config.json` shim.
- The successful export log for Core `gb10-tp2-202612250036` reports 60 graphs and 1,164 kernels; `/health` returned 200 on all quality rechecks.
- Regenerated `benchmark/poster.html` from the JSONs with `benchmark/make_poster.py`; the generator has no hard-coded KPI numbers.
- The benchmark, quality smoke and vision scripts ran against the live endpoint; all recorded gates passed (6/6 quality, 7/7 vision, 30k and one 1M-target needle).

## Clean-room end-to-end test — 2026-12-25 12:20–13:32 CET

After stopping the validated serving units, the complete source → build → export → serve → gate → benchmark path was repeated on luna + anna in a new directory (`/home/dev/nemochonk-repro-20261225`), with separate core and kernel caches. This was a clean source build on the same two hosts, driver and OS; **not** a fresh OS install or different hardware. The model files were reused from the verified local Hub download (all 14 files had matched the revision) through hardlinks, not downloaded again. The GPU clock unit stayed active; GPU memory was free (services stopped).

**What was done**

- Fresh copy of this repository at commit `0a6c9b1`, fresh clones of recipes `9c9d4860…` and FlashInfer `89f68c22…` including submodules, and the core checked out at `434b732f…` from the vendored bundle.
- All three patches applied with `scripts/apply-patches.sh`; `python3 -m py_compile` passed.
- Fresh `core/.venv` via `setup_preparation.py`, fresh Rust build, fresh kernel cache. Build tools were aligned on both hosts: Rust/Cargo `1.100.1`, uv `0.14.0`, protoc `37.1`; the clean build additionally needed the documented OpenSSL, liburing, protoc environment variables. The first build attempts exposed that anna lacked Rust/protoc and had a different uv; both hosts ended with the same versions.
- New random 64-hex rendezvous token, the 56-byte `config.json` shim, isolated `[paths]` config, and a new development signer (fingerprint `502aa2fa…`) created by export. The public publisher profile had to be copied to rank 1 and the signer approved on **both** nodes.
- Export attempt 1 stopped after graph capture with `FileNotFoundError: …/model/tekken.json` — a mistake in the test copy (two Hub files had not been hardlinked), not in the repo. Corrected.
- Export attempt 2 stopped at **Export native cores** with `error: index/shard mismatch for mtp_linear.qscale_weight: found in consolidated-00001-of-00004.safetensors`. This was a real gap: the lab checkout had an **uncommitted** `ignition/cli/serve.py` change. It is now captured as patch `0003-core-publisher-checkpoint-fallback.patch`. After applying it, export attempt 3 succeeded (log: `benchmark/cleanroom-20261225/logs/export-r0.log`).

**Result — functionally reproduced, not byte-identical**

| Metric | Validated run (Core 0036) | Clean-room export `gb10-tp2-202612251206` |
| --- | ---: | ---: |
| Graphs | 60 | **60** |
| Kernels / modules | 1,164 / 974 | 1,162 / 980 |
| `weights_bytes` in export plan | 29,278,677,219 | **same 29,278,677,219** |
| Loaded memory | 36.39 GiB | 36.03 GiB |
| KV pages / tokens | 186,678 / 23,894,784 | 187,328 / 23,977,984 |
| Snapshot slots | 3,749 | 3,762 |
| Quality smoke | 6/6 | **6/6** |
| Vision | 7/7 | **7/7** |
| 1M-target needle | PASS, 952,244 prompt tokens | **PASS, 952,244 prompt tokens** |
| Prefill 1k / 8k / 32k / 131k / 262k / 524k / 1M tok/s | 4,323 / 6,972 / 7,152 / 7,042 / 6,507 / 5,717 / 4,672 | 5,525 / 6,752 / 7,190 / 6,922 / 6,452 / 5,670 / 4,626 |
| Decode mean C1 / C2 / C4 / C8 / C16 tok/s | 122.9 / 194.7 / 286.4 / 400.7 / 558.6 | 120.7 / 197.8 / 280.7 / 394.7 / 563.3 |

The clean-room benchmark ran after the quality tests, so its 1k value (5,525) is comparable to the earlier four-repeat median (5,497), not to the 4,323 cold-start outlier. Excluding 1k, prefill changed by −3.2 % to +0.5 %; all decode means changed by −2.0 % to +1.6 %, inside the earlier run scatter. Graph count and weight bytes are identical; the kernel/module counts and residual memory figures differ slightly, consistent with fresh tuning caches and the lower free memory during this run (the export plan's free bytes dropped by 82 MB, reducing planned pages).

**Package drift:** fresh `uv sync` installed 97 distributions, matching the source's `uv.lock`, but 3 of the 93 non-editable pins were newer than the live-venv snapshot in `deploy/requirements.lock`: `Pygments 2.21.1` vs `2.21.0`, `cuda-pathfinder 1.10.2` vs `1.10.1`, `regex 2026.12.23` vs `2026.12.19`. The other 90 non-editable pins and all four editable packages match. Re-installing the full snapshot is not possible with current PyPI metadata (dry-run fails on an `nvidia-cublas` constraint); the snapshot remains a record, and exact package-level identity with the original run is therefore **not** fully guaranteed. These three packages are not on the model kernel path; the gates and performance above passed with the fresh source lock.

**Reproduced failures are now covered:** core source bundle, patch 0003, build environment (Rust/uv/protoc/OpenSSL/liburing), publisher profile on both ranks, signer approval on both ranks, config shim and rendezvous-token provisioning. The original service was restored afterwards: refs `gb10-tp2-202612250036` (luna) / `gb10-tp2-202612250037` (anna), `/health` 200 at 13:32.

Raw results and logs are in [`benchmark/cleanroom-20261225/`](../benchmark/cleanroom-20261225/README.md).

## What varies (do not treat these as constants)

- **C1 decode:** ten runs on the same Core 0036 gave mean **118.3**, median **119.9**, range **104.0–128.2 tok/s**. The fresh-service run showed 122.9 tok/s. A rerun should be reported as a series, not compared to one peak.
- **Prefill:** the first 1k point after a restart was 4,323 tok/s, while four repeats gave a median of 5,497 tok/s. An earlier cold 8k check was 5,106 followed by 6,745/6,979/6,862. Run-to-run prefill differences were about ±3–5 %.
- **Clocks and host state:** the GPU clock unit requests 3,003 MHz, but the GPUs settled around 2,500–2,528 MHz; CPU load, page cache, unified-memory state and background restores can change the numbers. Restart state and warmup/cache-reset order are part of the protocol for this reason.
- **Quality output text and sampling:** `temperature: 0` was sent with a fixed seed, but the core declares no sampling ranges and silently clamps it to its fixed default 1.0. The wording of answers therefore varied between runs (while the pass/fail gates stayed green); the stored JSON text is a sample, not a byte-exact expected output. Ten validation runs with the same prompt and seed produced ten different outputs. See [`experiments/validation_run/REPORT.md`](../experiments/validation_run/REPORT.md).

## Remaining gaps

- The clean-room test reused the same two hosts' OS, driver, GPU and verified checkpoint data. A fresh OS install on blank Spark hosts and a second hardware pair were not tested.
- `deploy/requirements.lock` was captured from the live venv; it is a reference pin, not a clean-room-installable requirements file. A source-lock rebuild differs in 3 of 93 non-editable package pins (see above), so source + package lock are not a byte-exact copy of the original venv.
- The live lab checkout had further uncommitted changes for other models: `core/ignition/preparation/host_memory.py`, generic recipes components and `recipes/deepseek41/staged.py` plus tests (DeepSeek V4.1 PR516). They are deliberately not bundled. The added generic recipe modules are not imported by Mistral-5, and the extra core path targets a tight DeepSeek export (the headroom default stays 8 GiB when the variable is unset). The clean-room export succeeded without them. The formerly uncommitted `core/ignition/cli/serve.py` change turned out to be required and is now patch 0003.
- The historical rows in the poster and benchmark tables are earlier lab states. They are recorded as measurements for comparison, not delivered as an automated regression harness; the old core binaries are not in the repository.
- The 26.12. [quality study](../experiments/quality_study/REPORT.md) now has PPL and full-vocab KL against the official FP8/MXFP4 checkpoint, plus 4-sample task evals and staged cores. It found +3.00–4.09 % PPL and 0.143–0.173 nats mean symmetric KL for NVFP4-Spark cores but uses small slices (2,048 tokens, 24 positions) and has no BF16-master reference. No multi-depth 1M sweep and no long-duration soak test; the 1M needle result covers one mid-context location.
- Exact numbers are not deterministic across hosts. A different Spark pair, TSMC bin, firmware or thermal state can shift absolute throughput; only the configuration and procedure are fully specified.
