# Deployment units

**Current lab runtime (29.12.2026): Docker containers on both nodes.** The systemd user units below are stopped/disabled and retained for rollback. See [`docker/README.md`](docker/README.md) for the active build, launch, verification and rollback commands; the GPU clock root unit remains in use.

These are systemd **user** units for the two serving ranks plus one **root** unit for the persistent GPU clock setting. They are examples from the validated lab (`luna` = rank 0, `anna` = rank 1). They contain `%h` for the user home and env variables from `flare.env`.

## Files

| File | Scope | Purpose |
| --- | --- | --- |
| `nemochonk.service` | user, rank 0 node | HTTP API, model ID, TP2, RoCE, 16 slots, MTP3, offline/no-advertise |
| `nemochonk-rank1.service` | user, rank 1 node | TP2 worker; no HTTP listener |
| `nemochonk-gpu-clock.service` | root, both nodes | persistent `nvidia-smi -lgc 3003,3003` + `boost-slider --vboost 4` |
| `flare.env.example` | template | `FLARE_HOST`, `FLARE_SERVE_RENDEZVOUS`, `FLARE_DEV_FINGERPRINT` |
| `checkpoint-config.json` | model directory | 56-byte architecture metadata shim required because the pinned Hub repo has no root `config.json` |
| `requirements.lock` | reference | 97-package snapshot of the validated Python venv (four editable packages noted in comments; not a clean-room-tested installer) |

## Install

```bash
# on both nodes
mkdir -p ~/.config/systemd/user ~/.config/nemochonk
cp deploy/flare.env.example ~/.config/nemochonk/flare.env
chmod 600 ~/.config/nemochonk/flare.env
# edit FLARE_HOST, FLARE_SERVE_RENDEZVOUS and FLARE_DEV_FINGERPRINT

sudo install -m 644 deploy/nemochonk-gpu-clock.service /etc/systemd/system/
sudo systemctl enable --now nemochonk-gpu-clock.service

# rank 0 node
cp deploy/nemochonk.service ~/.config/systemd/user/
systemctl --user enable --now nemochonk.service

# rank 1 node
cp deploy/nemochonk-rank1.service ~/.config/systemd/user/
systemctl --user enable --now nemochonk-rank1.service
```

The units assume the checkout at `%h/.local/share/eurokitty` (from the lab's euroKitty install) and the binary `%h/.local/share/eurokitty/engines/hyperflare/core/target/release/flare`. A manual Cargo build puts the binary in `core/flare-cli/target/release/flare`; create the symlink as described in `../docs/DEPLOYMENT.md`. The `LD_LIBRARY_PATH` points at the user-local liburing install used in the lab; adjust or remove it if your build puts liburing elsewhere.

`--memory-limit -8G` reserves 8 GiB, `--max-concurrency 16` sets the request slots, `--mtp-draft-tokens 3` enables MTP depth 3, and `--tensor-parallel 2 --roce-ring` selects the two-host TP2 transport. These are not environment-expanded; edit them in the units for a different target.

## Environment file

The shared rendezvous token is **not** in this directory: create byte-identical `~/.config/flare/rendezvous.token` files on both nodes (section 4 of `../docs/DEPLOYMENT.md`). Export and serving both consume it; mode must be `0600`.

`FLARE_HOST` is the address rank 0 binds to (`100.64.0.7` is the lab Tailscale address). `FLARE_SERVE_RENDEZVOUS` is `<rank0-ip>:29800` for serving; the export uses a different rendezvous port (29630) and is documented in `../docs/DEPLOYMENT.md`.

`FLARE_DEV_FINGERPRINT` is the SHA-256 of the raw `public_key` bytes in `~/.config/flare/development-publisher.json` (the local development signer created on first export). Example:

```bash
python3 - <<'PY'
import hashlib, json, pathlib
p = json.loads((pathlib.Path.home() / ".config/flare/development-publisher.json").read_text())[0]
print(hashlib.sha256(bytes(p["public_key"])).hexdigest())
PY
```

The fingerprint differs per installation. Both units pass it with `--dangerously-approve-key ${FLARE_DEV_FINGERPRINT}` and `--dangerously-accept-publisher local-development`; **rank 1 verifies the core too**, so both nodes need the public `~/.config/flare/development-publisher.json` (copy only the public JSON from the export node, never `development-signing-key.pem`) and their own trust approval. The clean-room test on 25.12. showed rank 1 failing with `core signer is not a configured publisher` and then `cannot read publisher profile …` until the public profile and trust entry were present on the second node. If you prefer interactive trust approval, omit those two flags and approve once in a foreground `flare run` on each node; otherwise the unit cannot start unattended.

## GPU clock unit

This is **not** a user unit. Install it as root if you want the measured clock lock:

- `ExecStart=/usr/bin/nvidia-smi -lgc 3003,3003`
- `ExecStart=/usr/bin/nvidia-smi boost-slider --vboost 4`

Under load the GPUs settled around 2,500–2,528 MHz instead of 2,184 MHz; 3003 MHz is not reached. No power/thermal throttling was observed. The head+clock change was not isolated, so remove the unit if you want stock clocks. It is `RemainAfterExit=yes` and survives reboot via `WantedBy=multi-user.target`.
