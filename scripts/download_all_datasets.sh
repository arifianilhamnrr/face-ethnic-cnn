#!/usr/bin/env bash
# Download semua dataset dari daftar riset (CNN etnis Indonesia)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source /root/.venv/bin/activate

LOG_DIR="$ROOT/data/download_logs"
mkdir -p "$LOG_DIR" "$ROOT/data/raw" "$ROOT/data/repos"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_DIR/main.log"; }

download_telkom() {
  local out="$ROOT/data/raw/telkom_5_etnis"
  mkdir -p "$out"
  log "Telkom: download Google Drive folder..."
  if gdown --folder "https://drive.google.com/drive/folders/1OxiaKOde7rnrPJi8OS1cH8ZP8aukChHu" -O "$out" 2>&1 | tee "$LOG_DIR/telkom.log"; then
    ln -sfn "$out" "$ROOT/data/raw/indonesian_ethnic"
    log "Telkom: selesai → $out"
  else
    cat > "$out/MANUAL_DOWNLOAD.txt" << 'EOF'
Google Drive folder tidak bisa diakses otomatis (perlu permission "Anyone with link").

Langkah manual:
1. Buka: https://drive.google.com/drive/folders/1OxiaKOde7rnrPJi8OS1cH8ZP8aukChHu
2. Download semua folder (Banjar, Bugis, Jawa, Melayu, Sunda)
3. Extract ke: data/raw/telkom_5_etnis/
4. Jalankan: python scripts/prepare_indonesian_ethnic_dataset.py
EOF
    log "Telkom: GAGAL otomatis — lihat $out/MANUAL_DOWNLOAD.txt"
  fi
}

download_imsfd() {
  local out="$ROOT/data/raw/imsfd"
  mkdir -p "$out"
  log "IMSFD: Mendeley membutuhkan login — buat instruksi manual"
  cat > "$out/MANUAL_DOWNLOAD.txt" << 'EOF'
IMSFD (Mendeley) tidak bisa diunduh otomatis tanpa akun Mendeley.

Langkah manual:
1. Buka: https://data.mendeley.com/datasets/f6f3y6ndgw/1
2. Klik "Download" (perlu login Mendeley gratis)
3. Extract ke: data/raw/imsfd/
EOF
}

download_fairface() {
  local out="$ROOT/data/raw/fairface"
  mkdir -p "$out"
  log "FairFace: images zip + labels + HF parquet..."
  gdown "1Z1RqRo0_JiavaZw2yzZG6WETdZQ8qX86" -O "$out/fairface_images_padding0.25.zip" 2>&1 | tee "$LOG_DIR/fairface_gdrive.log"
  gdown "1i1L3Yqwaio7YSOCj7ftgk8ZZchPG7dmH" -O "$out/fairface_label_train.csv"
  gdown "1wOdja-ezstMEp81tX1a-EYkFebev4h7D" -O "$out/fairface_label_val.csv"
  hf download HuggingFaceM4/FairFace --repo-type dataset --local-dir "$out/hf_parquet" \
    0.25/train-00000-of-00002-d405faba4f4b9b85.parquet \
    0.25/train-00001-of-00002-dd3cb68164727418.parquet \
    0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet 2>&1 | tee "$LOG_DIR/fairface_hf.log"
  if [ -f "$out/fairface_images_padding0.25.zip" ] && [ ! -d "$out/images_padding0.25" ]; then
    unzip -q -o "$out/fairface_images_padding0.25.zip" -d "$out/images_padding0.25"
  fi
  log "FairFace: selesai → $out"
}

download_utkface() {
  local out="$ROOT/data/raw/utkface"
  mkdir -p "$out/in_the_wild" "$out/aligned_cropped_hf"
  log "UTKFace: in-the-wild dari Google Drive..."
  gdown --folder "https://drive.google.com/drive/folders/1HROmgviy4jUUUaCdvvrQ8PcqtNg2jn3G" \
    -O "$out/in_the_wild" 2>&1 | tee "$LOG_DIR/utkface_wild.log"
  for f in "$out/in_the_wild"/part*.tar.gz; do
    [ -f "$f" ] && tar -xzf "$f" -C "$out/in_the_wild"
  done
  log "UTKFace: aligned cropped dari HuggingFace mirror..."
  hf download py97/UTKFace-Cropped --repo-type dataset --local-dir "$out/aligned_cropped_hf" 2>&1 | tee "$LOG_DIR/utkface_hf.log"
  if [ -f "$out/aligned_cropped_hf/UTKFace.tar.gz" ]; then
    tar -xzf "$out/aligned_cropped_hf/UTKFace.tar.gz" -C "$out/aligned_cropped_hf"
  fi
  log "UTKFace: selesai → $out"
}

download_kaggle() {
  local out="$ROOT/data/raw/kaggle_indonesian_public_figures"
  mkdir -p "$out"
  if [ -f "$HOME/.kaggle/kaggle.json" ]; then
    kaggle datasets download -d arifnuriman/indonesian-public-figure-faces -p "$out" --unzip 2>&1 | tee "$LOG_DIR/kaggle.log"
    log "Kaggle: selesai → $out"
  else
    cat > "$out/MANUAL_DOWNLOAD.txt" << 'EOF'
Butuh Kaggle API credentials:
1. Buat token di https://www.kaggle.com/settings → API → Create New Token
2. Simpan sebagai ~/.kaggle/kaggle.json (chmod 600)
3. Jalankan: kaggle datasets download -d arifnuriman/indonesian-public-figure-faces -p data/raw/kaggle_indonesian_public_figures --unzip
EOF
    log "Kaggle: SKIP — tidak ada ~/.kaggle/kaggle.json"
  fi
}

clone_repos() {
  local out="$ROOT/data/repos"
  for repo in \
    "https://github.com/dindamareta/Indonesian-Ethnicity-Recognition" \
    "https://github.com/joojs/fairface" \
    "https://github.com/farhannm/face-ethnicity-recognition"; do
    local name=$(basename "$repo")
    [ -d "$out/$name/.git" ] || git clone --depth 1 "$repo" "$out/$name"
    log "GitHub: $name OK"
  done
}

note_skipped() {
  cat > "$ROOT/data/raw/SKIPPED_DATASETS.txt" << 'EOF'
Dataset yang TIDAK bisa diunduh otomatis:

3. Aceh vs Non-Aceh (Univ Syiah Kuala) — tidak publik
   Hubungi: Telegram @unsyiah_lib
   Paper: https://etd.usk.ac.id/search/index.php?id=163427&p=show_detail

7. farhannm/face-ethnicity-recognition — repo dikloning, dataset tidak disertakan
EOF
}

case "${1:-all}" in
  telkom) download_telkom ;;
  imsfd) download_imsfd ;;
  fairface) download_fairface ;;
  utkface) download_utkface ;;
  kaggle) download_kaggle ;;
  repos) clone_repos ;;
  all)
    note_skipped
    clone_repos
    download_fairface
    download_utkface
    download_telkom
    download_imsfd
    download_kaggle
    log "=== SELESAI — cek data/DATASET_STATUS.txt ==="
    ;;
  *) echo "Usage: $0 [all|telkom|imsfd|fairface|utkface|kaggle|repos]"; exit 1 ;;
esac