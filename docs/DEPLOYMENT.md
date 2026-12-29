# Deployment

This is the step-by-step path from two fresh DGX Spark hosts to the running API. It describes the state that was validated on 25.12.2026. The commands are written for the lab layout; paths, node addresses and the signing fingerprint must be replaced for another installation.

## 1. Prerequisites

### Hardware and topology

- **2× NVIDIA DGX Spark**, each with a GB10 GPU, compute capability **12.1 (`sm_121`)**, **121 GiB unified RAM** and **20 CPU cores**.
- A direct **ConnectX-7 RoCE** fabric between the two hosts. The validated layout has both RoCE ports up (`ibdev2netdev`); Hyperflare is started with `--roce-ring`.
- Avoid running other GPU/memory-heavy work during export or measurement. The service itself reserves 8 GiB (`--memory-limit -8G`).

### Validated software

| Component | Version |
| --- | --- |
| OS / kernel | Ubuntu 24.04.5 LTS, `7.0.0-1027-nvidia`, aarch64 |
| NVIDIA driver | 580.196.07 |
| CUDA compiler | 13.0 (`cuda_13.0.r13.0`) |
| Python in the Hyperflare venv | 3.12.16 |
| PyTorch | 2.14.1+cu132 |
| Hyperflare | `434b732f30e3522d6c27b844be1b2cf6b7d83f1a` (`v0.7.11-10-g434b732f`) |
| hyperflare-recipes | `9c9d48606eda60b89e3028c3be4ac2c8b91a5818` |
| flashinfer fork | `89f68c22b6bbf1ef986ac054f59608c49f16ede2` |
| Build toolchain (clean-room test) | Rust/Cargo **1.100.1**, uv **0.14.0**, protoc **37.1**, ninja 1.13.2 |

The lab originally installed the engine through [euroKitty](https://github.com/abliter8-ai/euroKitty) (`4df49ea34b946d228d809e1162017d1f1b5d66e4`) and then moved to the commit above; euroKitty itself is not needed for the clean-room rebuild. Build prerequisites beyond distro packages: Rust/Cargo 1.100.1, uv 0.14.0, protoc 37.1, protoc includes, ninja 1.13.2, Python 3.12 headers, OpenSSL headers and liburing development/runtime libraries. On the lab nodes (no sudo) they were installed under `~/.cargo`, `~/.local/bin`, `~/.local/share/protoc`, `~/.local/opt/libssl` and `~/.local/opt/liburing`; a clean-room build on 25.12. needed those two user-local library prefixes and protoc in the environment. FlashInfer's submodules are initialised with `git submodule update --init --recursive`. The exact Python distribution set after `setup_preparation.py` is recorded in [`deploy/requirements.lock`](../deploy/requirements.lock).

The Python packages known to be in the validated `core/.venv` (97 distributions, including four editable packages from the pinned checkouts) are listed in [`deploy/requirements.lock`](../deploy/requirements.lock). It is a reference pin from the live lab venv, not a clean-room-tested installer. Record the CUDA compiler (`cuda_13.0.r13.0`) and driver separately: they are system packages, not Python distributions. Note that PyTorch's wheel is `cu132` (CUDA 13.2) while the system `nvcc` reports `cuda_13.0.r13.0`.

After using `euroKitty` on the lab nodes, `~/.local/share/eurokitty/engines/hyperflare/core/target/release/flare` is a symlink to `.../core/flare-cli/target/release/flare`. The deployed units call the former path. Create the symlink after a manual build if needed:

```bash
mkdir -p "$HYPERFLARE_ROOT/core/target/release"
ln -sfn "$HYPERFLARE_ROOT/core/flare-cli/target/release/flare" \
         "$HYPERFLARE_ROOT/core/target/release/flare"
```

### Pinned source checkouts

Run on **both** hosts:

```bash
export HYPERFLARE_ROOT="$HOME/.local/share/eurokitty/engines/hyperflare"
mkdir -p "$HYPERFLARE_ROOT" && cd "$HYPERFLARE_ROOT"

# The exact core commit is no longer served by GitHub (checked 2026-12-25:
# git fetch returns "not our ref", GitHub API returns 422). Use the bundled
# Git snapshot from this repository. From the repo root, set REPO_ROOT first:
#   export REPO_ROOT=/path/to/nemochonk-hyperflare
git clone "$REPO_ROOT/vendor/hyperflare-inference-434b732f.bundle" core
git -C core checkout --detach 434b732f30e3522d6c27b844be1b2cf6b7d83f1a

git clone https://github.com/abliter8-ai/hyperflare-recipes.git recipes
git -C recipes checkout --detach 9c9d48606eda60b89e3028c3be4ac2c8b91a5818

git clone https://github.com/abliter8-ai/flashinfer.git flashinfer
git -C flashinfer checkout --detach 89f68c22b6bbf1ef986ac054f59608c49f16ede2
git -C flashinfer submodule update --init --recursive
```

Build and link the environment (the two commands with `setup_preparation.py` are the Hyperflare/ignition bootstrap; the last one installs the patched recipe package in editable mode). The clean-room build used Rust/Cargo 1.100.1 and uv 0.14.0. Export these variables first (adjust the user-local paths if your prerequisites live elsewhere):

```bash
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$HOME/.local/opt/liburing/usr/lib/aarch64-linux-gnu"
export PKG_CONFIG_PATH="$HOME/.local/opt/liburing/usr/lib/aarch64-linux-gnu/pkgconfig:$HOME/.local/opt/libssl/usr/lib/aarch64-linux-gnu/pkgconfig"
export LIBRARY_PATH="$HOME/.local/opt/liburing/usr/lib/aarch64-linux-gnu:$HOME/.local/opt/libssl/usr/lib/aarch64-linux-gnu"
export OPENSSL_DIR="$HOME/.local/opt/libssl/usr"
export OPENSSL_LIB_DIR="$HOME/.local/opt/libssl/usr/lib/aarch64-linux-gnu"
export OPENSSL_INCLUDE_DIR="$HOME/.local/opt/libssl/usr/include"
export PROTOC="$HOME/.local/share/protoc/bin/protoc"
export PROTOC_INCLUDE="$HOME/.local/share/protoc/include"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cargo build --release --manifest-path "$HYPERFLARE_ROOT/core/flare-cli/Cargo.toml"
(cd "$HYPERFLARE_ROOT/core" \
  && python3 scripts/setup_preparation.py \
  && python3 scripts/setup_preparation.py link --flashinfer "$HYPERFLARE_ROOT/flashinfer")
uv pip install --python "$HYPERFLARE_ROOT/core/.venv/bin/python" \
  --no-deps -e "$HYPERFLARE_ROOT/recipes"
export PATH="$HYPERFLARE_ROOT/core/target/release:$PATH"
```

Use the same checkout state on both hosts. The export refuses to start if `source_identity` differs. A differing `weights.py` between the two machines was the cause of `rank zero rejected rank 1: source identity differs from rank zero's; every host must run the same checkout`.

## 2. Apply the patches

From the repository root, on both hosts:

```bash
export HYPERFLARE_ROOT="$HOME/.local/share/eurokitty/engines/hyperflare"
./scripts/apply-patches.sh
```

The script applies, or skips if already applied:

| Patch | Target | What it changes |
| --- | --- | --- |
| `patches/0001-core-storage-high-window.patch` | `core/ignition/preparation/core_storage.py` | adds the `FLARE_DEVICE_WINDOW_HIGH=1` device window used during this two-host export |
| `patches/0002-recipes-mistral5-nvfp4-dual.patch` | the six Mistral-5 recipe files | NVFP4 dense loader/schema, BF16→MXFP8 repack, target `lm_head` NVFP4, dual decode/verify weights, strict MXFP8 type checks, accounting and the bootstrap host-allocator fix |
| `patches/0003-core-publisher-checkpoint-fallback.patch` | `core/ignition/cli/serve.py` | publisher-license metadata lookup falls back to the assets directory when the generic inspector rejects the checkpoint's unindexed `mtp_linear.qscale_weight` |

The recipe patch is the combined result of the earlier `nemochonk_recipes_nvfp4.patch`, `nemochonk_lm_head_nvfp4.patch` and `nemochonk_decode_dual_nvfp4.patch` files. The merged patch was tested with `patch -p1` and `git apply` against the pinned commits; both changed trees pass `python3 -m py_compile` on the touched files. `0003` is required by the NemoChonk NVFP4-Spark checkpoint even though the same change was originally written for an EXL3 overlay; the clean-room test on 25.12. failed at export without it.

## 3. Download the checkpoint

On both hosts:

```bash
export MODEL_DIR="$HOME/models/hf/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark"
mkdir -p "$MODEL_DIR"
# huggingface_hub CLI (install with `pip install -U 'huggingface_hub[cli]'`):
hf download elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark \
  --revision 1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465 \
  --local-dir "$MODEL_DIR"
```

The repo is about 57.19 GB (53.26 GiB) in four consolidated shards. Keep the pinned revision: a different revision may have different weights/layout. Do not commit the weights or the token file to Git.

### Required local `config.json`

The pinned Hugging Face repository has no root `config.json`. Hyperflare's checkpoint resolver reads the architecture from `config.json` (or `model_index.json`); without it `ignition export` fails with `has no readable config.json architecture`. The lab added this 56-byte metadata file to the downloaded directory:

```bash
cp deploy/checkpoint-config.json "$MODEL_DIR/config.json"
cat "$MODEL_DIR/config.json"
# {"architectures":["NemoChonkForConditionalGeneration"]}
```

This is a metadata shim, not a weight file. It is included in this repo as [`deploy/checkpoint-config.json`](../deploy/checkpoint-config.json); the lab's four safetensors shards match the Hugging Face revision's LFS SHA-256 values, so the only additional file is this config. Do not change any other checkpoint file.

## 4. Export a TP2 core

The export is a two-rank operation. It takes several minutes; use the same **checkout state**, same **model revision**, and `FLARE_DEVICE_WINDOW_HIGH=1` on **both** hosts. Stop the serving units first if they are running.

### Shared rendezvous token

Both nodes need byte-identical, private copies of the shared token before the export and service start. The examples use `rendezvous.token` for both preparation (`--checkpoint-token-file`) and serving (`--rendezvous-token-file`); the file name is arbitrary, but the contents and path must be the same on both nodes.

```bash
install -d -m 700 "$HOME/.config/flare"
python3 -c 'import secrets; print(secrets.token_hex(32), end="")' > "$HOME/.config/flare/rendezvous.token"
chmod 600 "$HOME/.config/flare/rendezvous.token"
# copy the same file to the second node (example rank-1 host name: anna)
# scp "$HOME/.config/flare/rendezvous.token" anna:~/.config/flare/rendezvous.token
```

The token must contain 64 hex characters or at least 32 random bytes and be mode `0600` (upstream `docs/multi-host.md`). Do not reuse a Hugging Face token or SSH key and do not commit it. The lab also had an older `prep.token` from an earlier setup; this repo's commands and units use `rendezvous.token` consistently.

Rank 0, on the node that will serve HTTP:

```bash
export HYPERFLARE_ROOT="$HOME/.local/share/eurokitty/engines/hyperflare"
export CORE="$HYPERFLARE_ROOT/core"
export MODEL_DIR="$HOME/models/hf/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark"
export RANK0_IP=10.10.10.2                  # replace with this node's cluster address
export EXPORT_LOG="$HOME/nemochonk-export-rank0.log"
export EXPORT_UNIT="nemochonk-export-rank0"
export RANK0_RENDEZVOUS_PORT=29630

systemd-run --user --unit="$EXPORT_UNIT" --collect \
  --working-directory="$CORE" \
  --setenv=PATH="$CORE/.venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  --setenv=LD_LIBRARY_PATH="$HOME/.local/opt/liburing/usr/lib/aarch64-linux-gnu" \
  --setenv=PKG_CONFIG_PATH="$HOME/.local/opt/liburing/usr/lib/aarch64-linux-gnu/pkgconfig" \
  --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID \
  --setenv=FLARE_DEVICE_WINDOW_HIGH=1 \
  --property=StandardOutput=append:"$EXPORT_LOG" \
  --property=StandardError=append:"$EXPORT_LOG" \
  "$CORE/.venv/bin/ignition" export "$MODEL_DIR" \
    --repo-id elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark \
    --ranks 2 --gpus 0 --rendezvous "${RANK0_IP}:${RANK0_RENDEZVOUS_PORT}" --roce-ring \
    --checkpoint-token-file "$HOME/.config/flare/rendezvous.token" \
    --no-gpu-kv-codec --gdp-quantization mxfp8 --draft-head-quantization nvfp4 \
    --mtp-draft-tokens 3 --max-concurrency 16 --prefill-chunk-size 8192 --verbose
```

Rank 1, on the second node (the join command needs the same `HYPERFLARE_ROOT`, PATH and env; the `--checkpoint-token-file` must exist):

```bash
export CORE="$HYPERFLARE_ROOT/core"
export RANK0_IP=10.10.10.2
export EXPORT_LOG="$HOME/nemochonk-export-rank1.log"
export EXPORT_UNIT="nemochonk-export-rank1"

systemd-run --user --unit="$EXPORT_UNIT" --collect \
  --working-directory="$CORE" \
  --setenv=PATH="$CORE/.venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  --setenv=LD_LIBRARY_PATH="$HOME/.local/opt/liburing/usr/lib/aarch64-linux-gnu" \
  --setenv=PKG_CONFIG_PATH="$HOME/.local/opt/liburing/usr/lib/aarch64-linux-gnu/pkgconfig" \
  --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID \
  --setenv=FLARE_DEVICE_WINDOW_HIGH=1 \
  --property=StandardOutput=append:"$EXPORT_LOG" \
  --property=StandardError=append:"$EXPORT_LOG" \
  "$CORE/.venv/bin/ignition" join "${RANK0_IP}:29630" \
    --rank 1 --ranks 2 --gpu 0 \
    --checkpoint-token-file "$HOME/.config/flare/rendezvous.token"
```

Notes:

- Start rank 0 first, then rank 1 with the same rendezvous. The export port is **29630**; serving uses **29800**.
- `--no-gpu-kv-codec` frees 8 of the 48 GB10 SMs and only disables GPU KV compression.
- `--gdp-quantization mxfp8` and `--draft-head-quantization nvfp4` are part of the tested state.
- Do **not** add `--reuse-weights` while changing weight layouts (dense NVFP4, dual weights). Earlier reuse attempts on layout changes failed.
- Check the logs for `Exported cache entry` and for errors. The core is written below `~/.cache/flare/cores/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark/gb10-tp2-YYYYMMDDHHMM`.
- `--checkpoint-token-file` is only a path; never put token contents in this repo.

A successful export ended with (lab, 25.12.):

```text
Graphs: 60; kernels: 1164 in 974 modules
Exported cache entry: .../gb10-tp2-202612250036
```

The service selects a core through `~/.cache/flare/cores/refs/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` (text file with the core name). If a core is moved manually, update that ref; otherwise Flare reports `model entry … is not published`.

## 5. Approve the local signer (first use only)

Ignition signs every exported core on rank 0. Without `[publishing]` settings it creates a local development signer in `~/.config/flare/development-publisher.json` and a private key beside it (when `--config` points elsewhere, the two files are created beside that config file; then pass the public JSON explicitly with `--publisher-keys` to `flare run`). **Both ranks verify the core.** Copy only the public `development-publisher.json` to the second node at `~/.config/flare/development-publisher.json`; never copy `development-signing-key.pem`. A first load on each node requires either interactive namespace/license consent or both `--dangerously-approve-key <fingerprint>` and `--dangerously-accept-publisher local-development` (the shipped units pass both flags on rank 0 and rank 1, or copy the approved `trust.toml`).

Compute the fingerprint from the public key (SHA-256 of the raw public-key bytes):

```bash
python3 - <<'PY'
import hashlib, json, pathlib
p = json.loads((pathlib.Path.home() / ".config/flare/development-publisher.json").read_text())[0]
print(hashlib.sha256(bytes(p["public_key"])).hexdigest())
PY
```

Put the 64-character hex value into `FLARE_DEV_FINGERPRINT` in the env file on both nodes. The generated lab fingerprint is `2206cdcb...`; a new installation will have its own. The clean-room test on 25.12. generated `502aa2fa…` because its isolated config directory sat outside `~/.config/flare`; both nodes then needed that public profile and approval. See upstream `docs/cli-design.md` → “Signing and local development” for production signing.

## 6. Install and start the units

**Lab migration 29.12.2026:** current production uses Docker containers on both hosts instead of these user units. The user units are stopped/disabled and retained for rollback. Use [`deploy/docker/README.md`](../deploy/docker/README.md) for the container build/run commands and [`experiments/container_runtime_20261229/REPORT.md`](../experiments/container_runtime_20261229/REPORT.md) for the evidence. The clock unit remains active. Both hosts now boot `7.0.0-1028-nvidia` with driver `580.196.11`, not the historical `1027/.07` combination in the prerequisites table. The rest of this section is the original host-unit procedure.

On both hosts:

```bash
mkdir -p ~/.config/systemd/user ~/.config/nemochonk
cp deploy/flare.env.example ~/.config/nemochonk/flare.env
chmod 600 ~/.config/nemochonk/flare.env
# Edit FLARE_HOST, FLARE_SERVE_RENDEZVOUS, FLARE_DEV_FINGERPRINT.
cp deploy/nemochonk-gpu-clock.service /etc/systemd/system/   # root; both hosts
sudo systemctl enable --now nemochonk-gpu-clock.service

# rank 0 node:
cp deploy/nemochonk.service ~/.config/systemd/user/
systemctl --user enable --now nemochonk.service

# rank 1 node:
cp deploy/nemochonk-rank1.service ~/.config/systemd/user/
systemctl --user enable --now nemochonk-rank1.service
```

The units assume the lab directory `/home/$USER/.local/share/eurokitty` (expressed with systemd `%h`) and the liburing path under `$HOME/.local/opt/liburing`. Adjust those two paths if your build differs. Both units use `--memory-limit -8G`, `--max-concurrency 16`, `--mtp-draft-tokens 3` and `--tensor-parallel 2 --roce-ring`; rank 0 also has `--offline --no-advertise --host ${FLARE_HOST}`.

The clock unit is optional for correctness but was part of the measured configuration. It requests `nvidia-smi -lgc 3003,3003` and `boost-slider --vboost 4`; real clocks under load were about 2,500–2,528 MHz instead of 2,184 MHz. The 3003 request is not held. Remove the unit if you do not want a persistent clock change.

## 7. Verify the live service

```bash
curl -fsS http://100.64.0.7:8000/health
curl -fsS http://100.64.0.7:8000/v1/models | python3 -m json.tool | less
curl -fsS http://100.64.0.7:8000/metrics | grep -E '^flare_(speculative_draft_tokens|total_kv_pages|total_kv_tokens|snapshot_capacity) '
```

Expected (0036 core, lab):

- `/health`: `{"status":"ok"}`
- `/v1/models`: model ID `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`, `max_model_len: 1048576`
- `/metrics`: `flare_speculative_draft_tokens 3`, `flare_total_kv_pages 186678` (23,894,784 tokens; after a later restart 186,752 pages / 23,904,256 tokens), `flare_snapshot_capacity 3749`
- startup log: `Plan cache ... 36.39 GiB loaded · 71.92 GiB cache budget · ... · 3749 snapshot slots`, then `Startup complete`.

A minimal chat request:

```bash
curl -fsS http://100.64.0.7:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark","messages":[{"role":"user","content":"Say OK"}],"max_tokens":32,"temperature":0}'
```

The service exposes the usual OpenAI-style `/v1/chat/completions`, `/v1/models`, metrics and tokenize endpoints. It has no authentication unless you configure `--api-key-file`; bind it to a private/Tailnet address or put an authenticated proxy in front before exposing it.

## 8. Benchmark, gates and rollback

- Benchmark: see [`BENCHMARKING.md`](BENCHMARKING.md) and `scripts/nemochonk_bench.py`.
- Quality/vision: `scripts/quality_smoke.py` and `scripts/vision_suite.py` (include `--base`/`--model` if your endpoint differs).
- Rollback: write the previous core name into the ref file on both hosts (`gb10-tp2-202612242310` or `gb10-tp2-202612241550`), restart both user units, then re-check `/health` and `/metrics`. The running service does not need the recipe source; a **new export** from an older state does.
- Before a new export, keep the old core and the matching recipes/backups. Never delete the predecessor before the new core is validated.

## 9. What was not tested

- A clean-room **source rebuild, export and serve test** on the same two Spark hosts passed on 25.12. (fresh checkouts, fresh venv, empty kernel/core caches, three patches, new token/signer); see `../docs/REPRODUCIBILITY.md` and `../benchmark/cleanroom-20261225/`. A from-scratch OS install on blank Spark hosts was not repeated; the original lab had installed the system prerequisites manually. Three Python package pins in the fresh source build were newer than the live venv snapshot, and the clean-room core had 1,162 kernels / 980 modules versus 1,164 / 974; performance stayed inside the documented noise.
- A 1M-target mid-context needle passed on 25.12. (952,244 prompt tokens); there is no multi-depth 1M sweep or long-duration soak. The 26.12. [quality study](../experiments/quality_study/REPORT.md) now provides PPL, full-vocab KL and task evals, but on small slices and against the official FP8/MXFP4 checkpoint (no BF16 master is published). See `../docs/REPRODUCIBILITY.md` for what is pinned and what varies.
- The built-in vLLM `spark-recipe` path in the model card was not used or compared.
