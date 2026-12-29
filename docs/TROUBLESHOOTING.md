# Troubleshooting and known failure modes

## Export fails before it starts

### `source identity differs from rank zero's; every host must run the same checkout`

The two hosts have different recipe files. Compare `git -C recipes status`, git HEAD and `sha256sum` of the six changed Mistral-5 files; restore both hosts to the same state and restart the export. The export rejects mismatches rather than mixing graph and weight layouts.

### `44-bit virtual address limit` / device `external-0` on rank 1

The first export failed on a rank-1 external allocation above 16 TiB. Apply `patches/0001-core-storage-high-window.patch` and export with `FLARE_DEVICE_WINDOW_HIGH=1` **on both ranks**. This affects export only, not serving. Check the variable is present in the `systemd-run` environment of both ranks.

### Recipe checks fail on `dense_nvfp4`, missing `weight_global_scale`, or wrong shapes

Apply the full `patches/0002-recipes-mistral5-nvfp4-dual.patch` to the pinned recipes checkout. The dense NVFP4 projection expects `.weight` (uint8, half width), `.weight_scale` (E4M3, width/16) and `.weight_global_scale` (FP32 scalar). A checkpoint from another revision may have a different layout; this recipe was validated only for revision `1be4fe548bc73e47a4a1d3182aa0f3bba3c5b465`.

### Missing `mtp_linear.qscale_weight`

The NVFP4-Spark checkpoint left this one tensor as an orphan in shard 1 without indexing it, while `mtp_linear` itself is BF16. The recipe patch allows exactly this named orphan and keeps rejecting other unindexed tensors. If another missing tensor appears, do not add a generic ignore; inspect the checkpoint inventory first.

### `index/shard mismatch for mtp_linear.qscale_weight` after graph capture

This is the same unindexed orphan, but reported by the generic publisher metadata check during **Export native cores**, after capture. Apply `patches/0003-core-publisher-checkpoint-fallback.patch` (included by `scripts/apply-patches.sh`). It makes only the publisher-license lookup fall back to the assets directory on this `ValueError`; the recipe loader continues to exempt exactly that one tensor. Without that patch, attempt 2 of the 25.12. clean-room test failed at this point.

### Export seems to hang or takes much longer than usual

Export compiles and tunes a new core; it is not a cheap load. Ensure the units are stopped and the host has free memory. Do not add `--reuse-weights` while weight layout or quantisation changed; the dense-NVFP4, target-head and dual-weight exports need a full export. A failed/incomplete previous export may still hold disk or a device window; read the export log and stop the transient unit.

## Serving fails or picks the wrong core

### Container fails: `open /run/nvidia-persistenced/socket: no such file or directory`; host `nvidia-smi` says `Driver/library version mismatch`

An unattended `apt full-upgrade` can install a new kernel module and userspace NVIDIA libraries while the host is still running the old kernel. In the lab this happened on 29.12.2026: booted kernel `7.0.0-1027-nvidia` had module `580.196.07`, while `/usr/lib/.../libcuda.so.580.196.11` and `libnvidia-ml.so.580.196.11` were installed. An already-running `flare` process kept the deleted `.07` libraries mapped, so it still served; new Docker containers and `nvidia-smi` failed because new processes resolved the mismatched `.11` libraries and `nvidia-persistenced` had stopped. Reboot both nodes to the installed new kernel (`7.0.0-1028-nvidia`), then verify `nvidia-smi`, `systemctl is-active nvidia-persistenced` and `docker run --rm --gpus all ... nvidia-smi` before starting containers. Do not debug the container while host driver/library versions disagree.

### `model entry … is not published`

The core ref on one host points to a core name that is not in the local core directory. `~/.cache/flare/cores/refs/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark` must contain the same core name on luna and anna, and that directory must exist below `~/.cache/flare/cores/models/…`. After a manual move/copy, fix the ref; do not rely on the latest timestamp if you moved an old core.

### `flare run` refuses the local development signature

A newly exported core is signed by the local development key. First use needs interactive consent or both `--dangerously-approve-key <fingerprint>` and `--dangerously-accept-publisher local-development`. Recompute the fingerprint from `~/.config/flare/development-publisher.json` (`sha256(bytes(public_key))`) and set `FLARE_DEV_FINGERPRINT` in `~/.config/nemochonk/flare.env`. A key from another installation will not match. See `docs/cli-design.md` in the Hyperflare checkout.

### `/health` is 200 but `/v1/models` is missing, model length is wrong, or slots are lower

Check the exact core name in the ref and the plan/startup log. Expected for Core 0036: `max_model_len: 1048576`, `--max-concurrency 16`, `--mtp-draft-tokens 3`, `flare_snapshot_capacity 3749`, `flare_total_kv_tokens` around 23.9M. A wrong core or a failed rank 1 will show different values. Wait for both user units; `/health` alone can become 200 before a rank is fully ready.

### GPU memory plan is much larger or smaller than expected

The `recipe.py` accounting branch for `dense_nvfp4` + `dim == _NANO_HIDDEN_SIZE` must be applied. Without it, stored-byte scaling under-estimates the runtime layout after BF16→MXFP8 repacking. Conversely, if the weights were not actually decoded to the runtime format, something is wrong with the loader patch; verify `weights.py` and the export log's loaded/accounting numbers.

### Wrong path to `liburing` or no `flare` binary

The units use `%h/.local/share/eurokitty/engines/hyperflare/core/target/release/flare` and `%h/.local/opt/liburing/usr/lib/aarch64-linux-gnu`. If the build lives elsewhere, adjust those paths. A manual Cargo build puts the binary under `core/flare-cli/target/release/flare`; the unit path is a symlink created by the lab setup.

## Performance looks wrong

### C1 is 104 instead of 122

C1 varies 104–128 tok/s on Core 0036 across 10 runs (mean 118.3, median 119.9). Check for host background load, restores, monitoring or other GPU work before blaming the recipe. Run a baseline series in the same session and compare means, not single values. See [`BENCHMARKING.md`](BENCHMARKING.md#c1-variance-10-runs-from-the-same-core).

### First prefill is slow, then faster

The first 1k prefill point after a fresh start was 4,323 tok/s in the fresh-service full run; four repeats after it gave 5,443–5,520 (median 5,497). An earlier 8k check similarly started at 5,106 and then reached ~6,800–6,980. This is why the report uses a median for 1k and a repeated series for C1. The poster retains the fresh-service value.

### Decode is fast but prefill is catastrophic

You are probably running the rejected all-dense-NVFP4 core (`…0008`). Its C1 was 124.9 tok/s, but 8k prefill fell to 4,179 and 1M to 3,798 tok/s. Restore Core 2310 or 0036; see rollback below.

### Chunk 8192 is not universally faster

The 24.12. comparison showed 8k prefill +9.3 % and ≥32k +2–3 %, but 1k −2.7 % (noise), and the decode run had lower C2 and C8. The choice is based on the aggregate prefill evidence and several runs. Do not expect every point to improve.

### MTP depth, scheduler and other knobs made it slower

Tested and rejected: MTP-1/2/4, fixed MTP width 4, `--native-dense-activations`, autotune `audit`, alpha 0.8/1.2 and `throughput` scheduling. The numbers are in [`DECISIONS.md`](DECISIONS.md). Re-test only if a different core changes the base assumptions.

## Quality and safety

The gates are six smoke tests and seven vision tests. They do not prove BF16 parity. The target logits and decode weights are quantised; do not treat the smoke passes as an extensive quality audit. The 26.12. [quality study](../experiments/quality_study/REPORT.md) adds PPL and full-vocab KL against the official FP8/MXFP4 checkpoint and finds a measurable gap (+3.00–4.09 % PPL); it uses small slices and no BF16 master exists. Longer-context depth and large task benchmarks remain open; see [`DECISIONS.md`](DECISIONS.md#open-questions-do-not-hide).

The service has no API authentication by default. Bind to a private interface (`FLARE_HOST`) or configure an API-key file/proxy before exposing it. Do not put the rendezvous token file, API keys or Hugging Face tokens into Git.

## Rollback

1. On both hosts stop the user units.
2. Write `gb10-tp2-202612242310` (target head + clock) or `gb10-tp2-202612241550` (24.12. baseline) into `~/.cache/flare/cores/refs/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`.
3. Start both units again; check `/health` and `/metrics`.

The running service does not use the recipe checkout. Recipe backups are needed only for a **new export** at the older state; do not overwrite those before the rollback is validated. Never delete the predecessor core.
