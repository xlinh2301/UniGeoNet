#!/usr/bin/env bash
# Generic resumable dataset downloader with a disk guard.
#   usage: download_dataset.sh <name> <url> [<url> ...]
# Files go to data/<name>/zips, archives are extracted into data/<name>/.
# - Each file is fetched as NCHUNK parallel byte ranges (resumable per chunk).
# - Disk guard: before each file, require free - 2.2*size >= MIN_FREE_GB (default 150);
#   otherwise stop with exit code 3. A watchdog also aborts if free < MIN_FREE_GB mid-download.
# - After a verified extraction the archive is deleted (KEEP_ZIPS=1 to keep it).
# - .done markers make reruns skip finished steps.
set -uo pipefail

NAME=$1; shift
NCHUNK="${NCHUNK:-16}"
MIN_FREE_GB="${MIN_FREE_GB:-150}"
KEEP_ZIPS="${KEEP_ZIPS:-0}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="$ROOT/data/$NAME"
ZIPS="$DATA/zips"
mkdir -p "$ZIPS"

log() { echo "[$(date '+%F %T')] $*"; }
free_bytes() { df -B1 --output=avail "$DATA" | tail -1 | tr -d ' '; }
MIN_FREE=$(( MIN_FREE_GB * 1024 * 1024 * 1024 ))

fetch_chunk() {  # url out start end
  local url=$1 out=$2 s=$3 e=$4 want=$(( $4 - $3 + 1 )) have tries=0
  while :; do
    have=$(stat -c%s "$out" 2>/dev/null || echo 0)
    (( have >= want )) && return 0
    (( tries++ >= 50 )) && return 1
    curl -sL --retry 5 --connect-timeout 30 --speed-limit 2000 --speed-time 60 \
         -r $(( s + have ))-"$e" "$url" >> "$out" || sleep 5
  done
}

pdl() {  # url file size
  local url=$1 f=$2 size=$3 per i s e pids=() ok=1
  per=$(( (size + NCHUNK - 1) / NCHUNK ))
  mkdir -p "$ZIPS/$f.parts"
  for (( i=0; i<NCHUNK; i++ )); do
    s=$(( i * per )); e=$(( s + per - 1 )); (( e >= size )) && e=$(( size - 1 ))
    (( s > e )) && { : > "$ZIPS/$f.parts/$i"; continue; }
    fetch_chunk "$url" "$ZIPS/$f.parts/$i" $s $e & pids+=($!)
  done
  ( while sleep 60; do
      log "progress $f: $(( $(du -sb "$ZIPS/$f.parts" | cut -f1) * 100 / size ))% of $(( size / 1048576 )) MB, free $(( $(free_bytes) / 1073741824 )) GB"
      if (( $(free_bytes) < MIN_FREE )); then
        log "DISK GUARD: free < ${MIN_FREE_GB} GB, aborting $f"; kill "${pids[@]}" 2>/dev/null; pkill -P $$ curl; exit 0
      fi
    done ) & local mon=$!
  for p in "${pids[@]}"; do wait "$p" || ok=0; done
  kill "$mon" 2>/dev/null
  (( ok )) || return 1
  for (( i=0; i<NCHUNK; i++ )); do cat "$ZIPS/$f.parts/$i"; done > "$ZIPS/$f"
  [[ $(stat -c%s "$ZIPS/$f") -eq $size ]] || { log "size mismatch $f"; return 1; }
  rm -rf "$ZIPS/$f.parts"
}

extract() {  # file
  case "$1" in
    *.zip)            unzip -tq "$ZIPS/$1" >/dev/null && unzip -nq "$ZIPS/$1" -d "$DATA" ;;
    *.tar.gz|*.tgz)   tar -tzf "$ZIPS/$1" >/dev/null && tar -xzf "$ZIPS/$1" -C "$DATA" --skip-old-files ;;
    *.tar)            tar -xf "$ZIPS/$1" -C "$DATA" --skip-old-files ;;
    *.json|*.txt)     cp -n "$ZIPS/$1" "$DATA/" ;;
    *) log "unknown archive type $1"; return 1 ;;
  esac
}

fail=0
for url in "$@"; do
  f=$(basename "$url")
  dl_done="$ZIPS/$f.download.done"; ux_done="$ZIPS/$f.unzip.done"
  [[ -f "$ux_done" ]] && { log "skip $f (done)"; continue; }
  if [[ ! -f "$dl_done" ]]; then
    size=$(curl -sIL --max-time 30 "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}' | tail -1)
    [[ -z "$size" ]] && { log "FAILED: cannot get size for $url"; fail=1; continue; }
    need=$(( size * 22 / 10 )); free=$(free_bytes)
    if (( free - need < MIN_FREE )); then
      log "DISK GUARD: $f needs ~$(( need / 1073741824 )) GB, free $(( free / 1073741824 )) GB, floor ${MIN_FREE_GB} GB — stopping"
      exit 3
    fi
    log "downloading $f ($(( size / 1048576 )) MB, $NCHUNK chunks), free $(( free / 1073741824 )) GB"
    if pdl "$url" "$f" "$size"; then touch "$dl_done"; log "downloaded $f"
    else log "FAILED download $f"; fail=1; continue; fi
  fi
  log "extracting $f"
  if extract "$f"; then
    touch "$ux_done"; log "extracted $f"
    (( KEEP_ZIPS )) || { rm -f "$ZIPS/$f"; log "removed archive $f"; }
  else log "FAILED extract $f"; fail=1; fi
done
log "finished $NAME (fail=$fail), free $(( $(free_bytes) / 1073741824 )) GB"
exit $fail
