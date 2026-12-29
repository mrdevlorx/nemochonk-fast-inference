# Container serving on both DGX Sparks

The serving process runs in one Docker container per TP2 rank. The container
contains the validated `flare` binary and RDMA/CUDA runtime prerequisites; it
binds the host core cache and config at the same paths used by the host service.

This is the current documented deployment path. The old systemd user units in
`deploy/` are retained as rollback examples and must be disabled while the
container runs (both would try to bind the same API/rendezvous).

## Prerequisites

- Docker daemon accessible to the `dev` user; the NVIDIA container runtime hook
  and `--gpus all` working (`docker run --rm --gpus all ... nvidia-smi`).
- Host driver matches the running kernel. After an unattended driver/kernel
  upgrade, reboot both nodes before creating new GPU containers. In the lab,
  `nvidia-smi` host mismatch and missing
  `/run/nvidia-persistenced/socket` disappeared after rebooting to
  `7.0.0-1028-nvidia` / driver `580.196.11`.
- `/dev/infiniband` present and the two hosts connected over RoCE.
- `~/.config/flare/rendezvous.token` (mode 0600) and
  `~/.config/flare/development-publisher.json` present, same on both nodes.
- `~/.config/nemochonk/flare.env` with:

  ```
  FLARE_HOST=100.64.0.7
  FLARE_SERVE_RENDEZVOUS=10.10.10.2:29800
  FLARE_DEV_FINGERPRINT=<64-char local dev key fingerprint>
  ```

## Build (both nodes)

```bash
NEMOCHONK_IMAGE=nemochonk-hyperflare-runtime:20261229 \
  deploy/docker/build-image.sh
```

The script copies the installed
`~/.local/share/eurokitty/engines/hyperflare/core/target/release/flare` into a
temporary build context and builds the Ubuntu 24.04 image. It does not need
root and does not copy model weights; they remain in the host core cache.
Override `FLARE_BINARY` if the binary is elsewhere.

## Run

Start rank 1 (anna) first, then rank 0 (luna):

```bash
# anna
deploy/docker/run-container.sh 1
# luna
deploy/docker/run-container.sh 0
```

The script replaces an existing container with the same name
(`NEMOCHONK_CONTAINER_NAME`, default `nemochonk-hyperflare`). It uses:

- `--network host`, `--gpus all`, `--device /dev/infiniband`
- `--cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit nofile=524288:524288`
- UID/GID 1000, `HOME=/home/dev`, `--workdir /home/dev/.local/share/eurokitty`
- RW bind `/home/dev/.cache/flare` and `/home/dev/.config/flare`
- `--restart unless-stopped`, `--stop-timeout 60`, JSON-file log rotation

Before the first container start on each node, stop and disable the old host
unit:

```bash
# luna
systemctl --user disable --now nemochonk.service
# anna
systemctl --user disable --now nemochonk-rank1.service
```

Check:

```bash
docker ps --filter name=nemochonk-hyperflare
docker logs --tail 30 nemochonk-hyperflare
curl -fsS http://100.64.0.7:8000/health
curl -fsS http://100.64.0.7:8000/v1/models | python3 -m json.tool
```

## Rollback to host units

```bash
docker rm -f nemochonk-hyperflare      # both nodes
# luna
systemctl --user enable --now nemochonk.service
# anna
systemctl --user enable --now nemochonk-rank1.service
```

The image is rebuilt from the installed host binary; update the image tag when
the binary changes. The export path (new core creation) remains host-side and
needs the Python venv, recipes checkout and `FLARE_DEVICE_WINDOW_HIGH=1`.
