#!/usr/bin/env bash
# Download + extract BDD100K into data/bdd100k/.
# Source: Berkeley mirror (the old dl.cv.ethz.ch host is NXDOMAIN as of 2026-11-29).
# A single connection to the mirror runs at ~40 KB/s; 16 parallel byte-range chunks
# reach several MB/s, so each zip is fetched in chunks (each resumable with curl -C -,
# up to 5 tries per round) and then concatenated.
# Each finished step leaves a .done marker so reruns skip it.
set -uo pipefail

BASE_URL="${BASE_URL:-http://128.32.162.150/bdd100k}"
NCHUNK="${NCHUNK:-16}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="$ROOT/data/bdd100k"
ZIPS="$DATA/zips"
mkdir -p "$ZIPS"

FILES=(
  bdd100k_images_100k.zip     # 100k images: train 70k / val 10k / test 20k
  bdd100k_images_10k.zip      # 10k images (seg subset)
  bdd100k_labels.zip          # v1 JSON labels: boxes + lane polylines + drivable polygons
  bdd100k_det_20_labels.zip   # detection 2020 labels
  bdd100k_drivable_maps.zip   # drivable area masks
  bdd100k_seg_maps.zip        # semantic segmentation masks (10k)
  bdd100k_info.zip            # GPS/IMU info
)
# Not on the mirror (404): 2021/*_labels_trainval.zip for lane masks, ins_seg, pan_seg, sem_seg.

log() { echo "[$(date '+%F %T')] $*"; }

fetch_chunk() {  # url out start end
  local url=$1 out=$2 s=$3 e=$4 want=$(( $4 - $3 + 1 )) have tries=0
  while :; do
    have=$(stat -c%s "$out" 2>/dev/null || echo 0)
    (( have >= want )) && return 0
    (( tries++ >= 50 )) && return 1
    curl -s --retry 5 --connect-timeout 30 --speed-limit 2000 --speed-time 60 \
         -r $(( s + have ))-"$e" "$url" >> "$out" || sleep 5
  done
}

pdl() {  # name
  local f=$1 url="$BASE_URL/$1" size per i s e pids=() ok=1
  size=$(curl -sI --max-time 30 "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}' | tail -1)
  [[ -z "$size" ]] && { log "cannot get size for $f"; return 1; }
  per=$(( (size + NCHUNK - 1) / NCHUNK ))
  mkdir -p "$ZIPS/$f.parts"
  for (( i=0; i<NCHUNK; i++ )); do
    s=$(( i * per )); e=$(( s + per - 1 )); (( e >= size )) && e=$(( size - 1 ))
    fetch_chunk "$url" "$ZIPS/$f.parts/$i" $s $e & pids+=($!)
  done
  (
    while sleep 60; do
      log "progress $f: $(( $(du -sb "$ZIPS/$f.parts" | cut -f1) * 100 / size ))% of $(( size / 1048576 )) MB"
    done
  ) & local mon=$!
  for p in "${pids[@]}"; do wait "$p" || ok=0; done
  kill "$mon" 2>/dev/null
  (( ok )) || return 1
  for (( i=0; i<NCHUNK; i++ )); do cat "$ZIPS/$f.parts/$i"; done > "$ZIPS/$f"
  [[ $(stat -c%s "$ZIPS/$f") -eq $size ]] || { log "size mismatch $f"; return 1; }
  rm -rf "$ZIPS/$f.parts"
}

fail=0
for f in "${FILES[@]}"; do
  dl_done="$ZIPS/$f.download.done"
  ux_done="$ZIPS/$f.unzip.done"
  if [[ ! -f "$dl_done" ]]; then
    log "downloading $f ($NCHUNK chunks)"
    if pdl "$f" && unzip -tq "$ZIPS/$f" >/dev/null; then
      touch "$dl_done"; log "downloaded + verified $f"
    else
      log "FAILED download/verify $f"; fail=1; continue
    fi
  else
    log "skip download $f (done)"
  fi
  if [[ ! -f "$ux_done" ]]; then
    log "unzipping $f"
    if unzip -nq "$ZIPS/$f" -d "$DATA"; then touch "$ux_done"; log "unzipped $f"; else
      log "FAILED unzip $f"; fail=1; fi
  else
    log "skip unzip $f (done)"
  fi
done
log "finished (fail=$fail)"
exit $fail
