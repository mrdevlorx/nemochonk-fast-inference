#!/usr/bin/env bash
# Build the runtime image from the already validated Host Hyperflare binary.
# Serving needs only this binary and the host-mounted core cache; export still
# uses the host checkout and Python environment.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
IMG=${NEMOCHONK_IMAGE:-nemochonk-hyperflare-runtime:20261229}
SRC=${FLARE_BINARY:-$HOME/.local/share/eurokitty/engines/hyperflare/core/target/release/flare}

if [[ ! -f "$SRC" ]]; then
  echo "missing flare binary: $SRC" >&2
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo "docker daemon is not available to $(id -un)" >&2
  exit 1
fi
REV=$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cp -L "$SRC" "$TMP/flare"
chmod 0755 "$TMP/flare"
cp "$HERE/Dockerfile" "$TMP/Dockerfile"

echo "building $IMG from $SRC (binary sha256 $(sha256sum "$TMP/flare" | cut -d' ' -f1))"
docker build --network host \
  --build-arg HYPERFLARE_GIT_REV="$REV" \
  --label "org.opencontainers.image.revision=$REV" \
  -t "$IMG" "$TMP"
docker image inspect "$IMG" --format 'image {{.Id}} repo-digests={{.RepoDigests}}'
