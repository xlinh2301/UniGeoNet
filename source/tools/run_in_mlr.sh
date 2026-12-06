#!/usr/bin/env bash
# Execute any command inside an optional Docker container anchored at source/.
set -euo pipefail

CONTAINER="${MLR_CONTAINER:-pytorch-dev}"
SOURCE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONTAINER_WORKDIR="${CONTAINER_WORKDIR:-$SOURCE_DIR}"

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 2
fi

exec docker exec \
  --user "$(id -u):$(id -g)" \
  --workdir "$CONTAINER_WORKDIR" \
  --env PYTHONPATH="$CONTAINER_WORKDIR" \
  --env USER="${USER:-researcher}" \
  --env LOGNAME="${USER:-researcher}" \
  --env HOME="/tmp" \
  --env TORCH_HOME="/tmp/.torch" \
  --env MPLCONFIGDIR="/tmp/.mplconfig" \
  "$CONTAINER" \
  "$@"
