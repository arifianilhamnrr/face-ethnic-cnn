#!/usr/bin/env bash
# Unduh IMSFD lengkap dari Mendeley (~6 GB).
# Pakai URL publik Mendeley → redirect ke S3 EU (memang agak pelan dari Asia).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-$ROOT/data/raw/imsfd/mendeley_meta}"
OUT_FILE="$OUT_DIR/imsfd_mendeley.zip"
MENDELEY_URL="https://data.mendeley.com/public-api/zip/f6f3y6ndgw/download/1"

mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$ROOT/data/download_logs/mendeley_zip.log"; }

if [[ -f "$OUT_FILE" ]] && unzip -t "$OUT_FILE" >/dev/null 2>&1; then
  log "Zip sudah valid: $OUT_FILE ($(du -h "$OUT_FILE" | cut -f1))"
  exit 0
fi

# aria2 bisa resume jika ada file .aria2
if [[ -f "${OUT_FILE}.aria2" ]]; then
  log "Lanjut unduhan (resume aria2) — $(du -h "$OUT_FILE" 2>/dev/null | cut -f1 || echo 0)"
elif [[ -f "$OUT_FILE" ]]; then
  log "Zip tidak lengkap — hapus partial dan unduh ulang"
  rm -f "$OUT_FILE"
fi

log "Mulai unduh IMSFD (~6 GB) → $OUT_FILE"
log "URL: $MENDELEY_URL"

# aria2: 16 koneksi paralel ke S3 (Range 206 didukung) — biasanya lebih cepat dari curl single-thread
if command -v aria2c >/dev/null 2>&1; then
  log "Metode: aria2c (16 connections)"
  aria2c \
    -x16 -s16 -k1M \
    --follow-metalink=false \
    --max-tries=10 --retry-wait=5 \
    --timeout=120 --connect-timeout=30 \
    --allow-overwrite=true \
    --file-allocation=trunc \
    --summary-interval=60 \
    -d "$OUT_DIR" -o "$(basename "$OUT_FILE")" \
    "$MENDELEY_URL" 2>&1 | tee -a "$ROOT/data/download_logs/mendeley_zip.log"
else
  log "Metode: curl -L (fallback)"
  curl -L --retry 10 --retry-delay 5 --retry-all-errors \
    --speed-time 300 --speed-limit 5120 \
    -o "$OUT_FILE" "$MENDELEY_URL" \
    -w "\nHTTP:%{http_code} SIZE:%{size_download}\n" \
    2>&1 | tee -a "$ROOT/data/download_logs/mendeley_zip.log"
fi

if unzip -t "$OUT_FILE" >/dev/null 2>&1; then
  log "Selesai & zip valid: $(du -h "$OUT_FILE" | cut -f1)"
else
  log "ERROR: zip corrupt — jalankan ulang script"
  exit 2
fi