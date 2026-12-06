#!/usr/bin/env bash
# Resumable Google Drive dataset downloader with a disk guard.
#   usage: download_gdrive.sh <name> <est_GB_each> <id>:<filename> [<id>:<filename> ...]
# Files go to data/<name>/zips. .tar.gz/.tgz/.zip are extracted into data/<name>/
# and then deleted (KEEP_ZIPS=1 to keep them); .rar parts are only downloaded.
# Disk guard: before each file, require free - 2.2*est >= MIN_FREE_GB (default 150), else exit 3.
set -uo pipefail
NAME=$1; EST_GB=$2; shift 2
MIN_FREE_GB="${MIN_FREE_GB:-150}"; KEEP_ZIPS="${KEEP_ZIPS:-0}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="$ROOT/data/$NAME"; ZIPS="$DATA/zips"; mkdir -p "$ZIPS"
log() { echo "[$(date '+%F %T')] $*"; }
free_gb() { df -BG --output=avail "$DATA" | tail -1 | tr -dc 0-9; }

fail=0
for spec in "$@"; do
  id=${spec%%:*}; f=${spec#*:}
  dl="$ZIPS/$f.download.done"; ux="$ZIPS/$f.unzip.done"
  [[ -f "$ux" ]] && { log "skip $f (done)"; continue; }
  if [[ ! -f "$dl" ]]; then
    fr=$(free_gb)
    if (( fr - EST_GB * 22 / 10 < MIN_FREE_GB )); then
      log "DISK GUARD: free ${fr} GB, $f needs ~$(( EST_GB * 22 / 10 )) GB, floor ${MIN_FREE_GB} GB — stopping"; exit 3
    fi
    log "downloading $f (id $id), free ${fr} GB"
    ok=0
    for try in 1 2 3 4 5; do
      if gdown --continue -O "$ZIPS/$f" "https://drive.google.com/uc?id=$id" 2>&1 | tr '\r' '\n' | grep -vE '^\s*[0-9]+%|^$' ; [[ ${PIPESTATUS[0]} -eq 0 && -s "$ZIPS/$f" ]]; then ok=1; break; fi
      log "retry $try for $f"; sleep 30
    done
    (( ok )) || { log "FAILED download $f"; fail=1; continue; }
    touch "$dl"; log "downloaded $f ($(du -h "$ZIPS/$f" | cut -f1)), free $(free_gb) GB"
  fi
  case "$f" in
    *.tar.gz|*.tgz) log "extracting $f"; tar -xzf "$ZIPS/$f" -C "$DATA" --skip-old-files && r=0 || r=1 ;;
    *.zip)          log "extracting $f"; unzip -nq "$ZIPS/$f" -d "$DATA" && r=0 || r=1 ;;
    *) log "kept $f (no auto-extract)"; continue ;;
  esac
  if (( r == 0 )); then touch "$ux"; log "extracted $f"; (( KEEP_ZIPS )) || { rm -f "$ZIPS/$f"; log "removed archive $f"; }
  else log "FAILED extract $f"; fail=1; fi
done
log "finished $NAME (fail=$fail), free $(free_gb) GB"
exit $fail
