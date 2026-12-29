# Container runtime migration — luna and anna, 2026-12-29

## Result

The production NemoChonk service now runs inside a Docker container on **both**
DGX Spark hosts. The old host systemd user units are stopped and disabled. The
containerized TP2 pair serves `/health` 200 and completes chat generation.
The container `--restart unless-stopped` policy survived a full reboot test of
both nodes: both containers were auto-started and `/health` returned 200 again.

| Host | Role | Container | Image ID | Binary SHA-256 |
| --- | --- | --- | --- | --- |
| luna | TP2 rank 0, API | `nemochonk-hyperflare` (`335d038dda15…`) | host-built, tag `nemochonk-hyperflare-runtime:20261229`, ID `sha256:27be3635121a…` | `8e8db43b99ad1a73…` |
| anna | TP2 rank 1 | `nemochonk-hyperflare` (`e4d7170945e5…`) | host-built, same tag, ID `sha256:3647e37c95a1…` | same `8e8db43b99ad1a73…` |

The two images were built independently from the same Ubuntu 24.04 base digest
and recipe. Their image IDs differ, but the embedded `flare` binary has the same
SHA-256 as the validated host binary on both nodes. Raw Docker metadata and logs
are in [raw/](raw/) and [logs/](logs/).

## What changed

1. **Blocker fixed before Docker GPU could work.** Both hosts had an
   unattended full-upgrade on 2026-12-29 21:35–21:37 local time (apt history).
   It installed kernel `7.0.0-1028-nvidia` with NVIDIA userspace `580.196.11`,
   but the nodes were still booted into kernel `7.0.0-1027-nvidia` with module
   `580.196.07`. `nvidia-smi` on the host reported
   `Failed to initialize NVML: Driver/library version mismatch`. The already
   running host `flare` process still held the deleted older `.07` libraries in
   memory, which masked the problem. New GPU containers failed with
   `open /run/nvidia-persistenced/socket: no such file or directory`.
   Stopping the host serving units and rebooting both Sparks (through a
   privileged Docker helper) loaded `7.0.0-1028-nvidia` / driver `580.196.11`.
   `nvidia-persistenced` became active and `docker run --gpus all ... nvidia-smi`
   reported `NVIDIA GB10, 580.196.11` on both hosts.
2. **Runtime image:** [deploy/docker/Dockerfile](../../deploy/docker/Dockerfile)
   starts from `ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09`,
   installs RDMA userspace (`ibverbs-providers`, `libibverbs1`, `librdmacm1t64`,
   `libnl-3-200`, `libnl-route-3-200`, `libnuma1`, `liburing2`, `curl`) and
   copies the validated `flare` binary to `/opt/nemochonk/bin/flare`.
   The UID-1000 account is named `dev` with home `/home/dev`, matching the host
   cache/config paths. This was needed after the first image attempt: Ubuntu's
   default UID-1000 user `ubuntu` has home `/home/ubuntu`, and the binary looked
   for the core cache there even with `HOME=/home/dev`.
3. **Container runtime:** [deploy/docker/run-container.sh](../../deploy/docker/run-container.sh)
   uses `--network host`, `--gpus all`, `--device /dev/infiniband`,
   `--cap-add IPC_LOCK`, `--ulimit memlock=-1`, `--ulimit nofile=524288`,
   `--user 1000:1000`, bind mounts `~/.cache/flare` and `~/.config/flare`, and
   `--restart unless-stopped`. Rank 1 is started first, then rank 0. The
   environment file is `~/.config/nemochonk/flare.env` (mode 0600) with
   `FLARE_HOST`, `FLARE_SERVE_RENDEZVOUS`, `FLARE_DEV_FINGERPRINT`.
4. **Host units disabled:** `nemochonk.service` on luna and
   `nemochonk-rank1.service` on anna are `inactive` and `disabled`; the unit
   files remain on disk for rollback. Docker containers bind port 8000 directly
   in the host network namespace. `ss` shows the listener owned by
   `/opt/nemochonk/bin/flare` (host PID 11682 before reboot; container process).

## Verification evidence

- Container start config: [`raw/container_summary.json`](raw/container_summary.json),
  [`raw/docker_inspect_luna.json`](raw/docker_inspect_luna.json),
  [`raw/docker_inspect_anna.json`](raw/docker_inspect_anna.json).
- Startup logs: rank 0 `Startup complete. 25.4s`; rank 1 `Startup complete` and
  `Serving rank 1 of 2 for rank zero at 10.10.10.2:29800`; both logged
  `Connect RoCE transport. 2 rails per peer (experimental hardware-hairpin ring)`.
  See [`logs/docker_luna.log`](logs/docker_luna.log) and
  [`logs/docker_anna.log`](logs/docker_anna.log).
- `/health` returned **200**; `/v1/models` returned
  `elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark`.
- Three chat completions with `thinking_token_budget=32` and `max_tokens=128`
  returned HTTP 200, finish `stop`, and actual text. See
  [`raw/container_smoke.json`](raw/container_smoke.json).
- After a full reboot of both hosts (not just `docker restart`), the containers
  were auto-started with `StartedAt` timestamps about 21:04:13 UTC and
  `/health` returned 200 without manual start. Post-reboot chat returned literal
  `CONTAINER_OK`; see [`raw/post_reboot_chat.json`](raw/post_reboot_chat.json).
- `docker top` shows the server runs as user `dev` with command
  `/opt/nemochonk/bin/flare run ...`; the binary SHA-256 inside each container
  equals the host binary SHA-256 `8e8db43b99ad1a73…`.
- Host `systemctl --user is-active` reports inactive for both old units;
  `is-enabled` reports disabled for the applicable unit.

## Limits / state

- This migration did not repeat the full C1–C16 throughput benchmark or the
  quality suite inside the container. A quick generation check succeeded; the
  host driver was upgraded from `580.196.07` to `580.196.11` by the unattended
  package update, so historical throughput numbers should not be assumed
  bit-for-bit unchanged until a fresh benchmark is run.
- The `nemochonk-gpu-clock.service` root unit remains active after reboot; its
  CPU/GPU clock command now runs under the updated driver.
- The container image for serving does not include the Python/export environment;
  exporting a new core still uses the host checkout and venv. This is intentional:
  the serving path only needs the `flare` binary and the mounted core cache.
- Rollback: `docker rm -f nemochonk-hyperflare`, then re-enable/start the old
  user unit on each node. The old units are intentionally left untouched.

_Stand: 2026-12-29. Source: container deployment and logs captured on luna and
anna; repo files in `deploy/docker/` and this experiment directory._
