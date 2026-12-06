#!/usr/bin/env bash
# Render BDD100K lane masks (train/val) from the 2018 per-image labels with the BDD100K toolkit.
# Usage: render_bdd_lanes.sh <python_with_bdd100k>
set -uo pipefail
PY=$1; ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; B="$ROOT/data/bdd100k"
until [[ -d "$B/labels_2018/100k/val" ]]; do sleep 60; done
OUT="$B/labels/lane_2018"; mkdir -p "$OUT"
for s in val train; do
  [[ -s "$OUT/lane_${s}_scalabel.json" ]] || "$PY" -I "$ROOT/source/tools/bdd_lane2018_to_scalabel.py" "$B/labels_2018/100k/$s" "$OUT/lane_${s}_scalabel.json" || continue
  "$PY" "$ROOT/source/tools/bdd_lanemark_masks.py" "$OUT/lane_${s}_scalabel.json" "$OUT/masks/$s" 8 \
    && echo "rendered $s: $(ls "$OUT/masks/$s" | wc -l) masks"
done
echo "[$(date '+%F %T')] lane rendering done"
