#!/usr/bin/env bash
# Run/replace the serving container for one TP2 rank on this host.
# Usage: deploy/docker/run-container.sh 0|luna   or   1|anna
set -euo pipefail

ROLE=${1:-}
case "$ROLE" in
  0|luna|rank0) ROLE=0 ;;
  1|anna|rank1) ROLE=1 ;;
  *) echo "usage: $0 0|luna|rank0  or  $0 1|anna|rank1" >&2; exit 2 ;;
esac

IMG=${NEMOCHONK_IMAGE:-nemochonk-hyperflare-runtime:20261229}
NAME=${NEMOCHONK_CONTAINER_NAME:-nemochonk-hyperflare}
ENV_FILE=${NEMOCHONK_ENV_FILE:-$HOME/.config/nemochonk/flare.env}
if [[ ! -r "$ENV_FILE" ]]; then
  echo "missing env file: $ENV_FILE (see deploy/flare.env.example)" >&2
  exit 1
fi
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a
: "${FLARE_SERVE_RENDEZVOUS:?FLARE_SERVE_RENDEZVOUS missing}"

CACHE="$HOME/.cache/flare"
CONFIG="$HOME/.config/flare"
if [[ ! -d "$CACHE" || ! -r "$CONFIG/rendezvous.token" ]]; then
  echo "missing $CACHE or $CONFIG/rendezvous.token" >&2
  exit 1
fi

COMMON=(
  --name "$NAME"
  --restart unless-stopped
  --stop-timeout 60
  --network host
  --gpus all
  --device /dev/infiniband
  --cap-add IPC_LOCK
  --ulimit memlock=-1:-1
  --ulimit nofile=524288:524288
  --user 1000:1000
  --workdir /home/dev/.local/share/eurokitty
  -e HOME=/home/dev
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID
  --mount "type=bind,src=$CACHE,dst=/home/dev/.cache/flare"
  --mount "type=bind,src=$CONFIG,dst=/home/dev/.config/flare"
  --log-driver json-file
  --log-opt max-size=50m
  --log-opt max-file=3
  --label "com.nemochonk.role=rank${ROLE}"
  --label "com.nemochonk.image=$IMG"
)

if [[ "$ROLE" == 0 ]]; then
  : "${FLARE_HOST:?FLARE_HOST missing for rank 0}"
  : "${FLARE_DEV_FINGERPRINT:?FLARE_DEV_FINGERPRINT missing for rank 0}"
  ARGS=(
    run NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark
    --served-model-name elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark
    --host "$FLARE_HOST" --port 8000 --no-advertise --offline
    --dangerously-approve-key "$FLARE_DEV_FINGERPRINT"
    --dangerously-accept-publisher local-development
    --rank 0 --rendezvous "$FLARE_SERVE_RENDEZVOUS"
    --tensor-parallel 2 --roce-ring
    --rendezvous-token-file /home/dev/.config/flare/rendezvous.token
    --max-concurrency 16 --mtp-draft-tokens 3 --memory-limit -8G
  )
else
  ARGS=(
    run --rank 1 --rendezvous "$FLARE_SERVE_RENDEZVOUS"
    --tensor-parallel 2 --roce-ring
    --rendezvous-token-file /home/dev/.config/flare/rendezvous.token
    --max-concurrency 16 --mtp-draft-tokens 3 --memory-limit -8G
  )
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d "${COMMON[@]}" "$IMG" "${ARGS[@]}"
echo "started $NAME on role rank$ROLE; inspect with: docker logs -f $NAME"
