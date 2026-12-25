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

## Checks actually performed on 2026-12-25

- Applied `patches/0002-recipes-mistral5-nvfp4-dual.patch` to a clean archive of recipes `9c9d4860…`; all six resulting Mistral-5 files have the same SHA-256 as the running lab checkout.
- The live source heads equal the three pinned commits above.
- Checked the config shim end to end at resolver level in a temporary metadata directory: without it the resolver reports `has no readable config.json architecture`; with the 56-byte shim it resolves alias `nemochonk-nano`.
- Compared all 14 files of the Hub revision `1be4fe54…`: the four shard SHA-256 values equal the LFS object ids (table above), and the other ten files (including `tekken.json`) match the pinned download. The model directory adds only the `config.json` shim.
- The successful export log for Core `gb10-tp2-202612250036` reports 60 graphs and 1,164 kernels; `/health` returned 200 on all quality rechecks.
- Regenerated `benchmark/poster.html` from the JSONs with `benchmark/make_poster.py`; the generator has no hard-coded KPI numbers.
- The benchmark, quality smoke and vision scripts ran against the live endpoint; all recorded gates passed (6/6 quality, 7/7 vision, 30k and one 1M-target needle).

## What varies (do not treat these as constants)

- **C1 decode:** ten runs on the same Core 0036 gave mean **118.3**, median **119.9**, range **104.0–128.2 tok/s**. The fresh-service run showed 122.9 tok/s. A rerun should be reported as a series, not compared to one peak.
- **Prefill:** the first 1k point after a restart was 4,323 tok/s, while four repeats gave a median of 5,497 tok/s. An earlier cold 8k check was 5,106 followed by 6,745/6,979/6,862. Run-to-run prefill differences were about ±3–5 %.
- **Clocks and host state:** the GPU clock unit requests 3,003 MHz, but the GPUs settled around 2,500–2,528 MHz; CPU load, page cache, unified-memory state and background restores can change the numbers. Restart state and warmup/cache-reset order are part of the protocol for this reason.
- **Quality output text:** temperature 0 and fixed seed were used, but the wording of answers varied between runs while the pass/fail gates stayed green. The stored JSON text is a sample, not a byte-exact expected output.

## Remaining gaps

- A clean-room install on a fresh pair of Spark hosts from the instructions was not repeated. Patch application, file hashes, pin checks and script execution were checked; the full install is not certified.
- `deploy/requirements.lock` was captured from the live venv; it is a reference pin, not a tested clean-room requirements install. The editable local packages are installed from the pinned checkouts as described in `docs/DEPLOYMENT.md`.
- The live lab checkout also had local changes used by other models: `core/ignition/cli/serve.py` and `core/ignition/preparation/host_memory.py`, generic recipes components plus `recipes/deepseek41/staged.py` and its tests (DeepSeek V4.1 PR516 work). They are not in the two bundled patches; the added generic recipe modules are not imported by Mistral-5, and the extra core paths target EXL3 or a tight DeepSeek export (the headroom default stays 8 GiB when the variable is unset). The successful export was made from that checkout, so a fresh export without these extras was not separately exercised.
- The historical rows in the poster and benchmark tables are earlier lab states. They are recorded as measurements for comparison, not delivered as an automated regression harness; the old core binaries are not in the repository.
- No perplexity/logit comparison, no multi-depth 1M sweep, no long-duration soak test. The 1M needle result covers one mid-context location.
- Exact numbers are not deterministic across hosts. A different Spark pair, TSMC bin, firmware or thermal state can shift absolute throughput; only the configuration and procedure are fully specified.
