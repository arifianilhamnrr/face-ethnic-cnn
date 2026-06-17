#!/usr/bin/env python3
"""
Script untuk menyiapkan dataset Telkom University 5 Etnis Indonesia
(Banjar, Bugis, Jawa, Melayu, Sunda) menjadi struktur yang kompatibel
dengan training script kita (data/processed/<kelas>/*.jpg).

Setelah download via gdown ke data/raw/indonesian_ethnic,
jalankan script ini untuk:
- Menemukan struktur asli (bisa flat per kelas atau subfolder)
- Membuat split train/val (default 80/20 stratified)
- Menyalin (atau hardlink jika memungkinkan) ke data/processed/

Contoh pemakaian:
    python scripts/prepare_indonesian_ethnic_dataset.py \
        --raw_dir data/raw/indonesian_ethnic \
        --processed_dir data/processed \
        --val_split 0.2
"""
import argparse
import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

ETHNIC_CLASSES = ["Banjar", "Bugis", "Jawa", "Melayu", "Sunda"]

def find_images_in_class_dir(class_dir: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [p for p in class_dir.rglob("*") if p.suffix.lower() in exts]

def prepare_dataset(raw_dir: str, processed_dir: str, val_split: float = 0.2, seed: int = 42):
    raw = Path(raw_dir)
    proc = Path(processed_dir)
    proc.mkdir(parents=True, exist_ok=True)

    random.seed(seed)

    stats = {}

    for cls in ETHNIC_CLASSES:
        # Cari folder yang cocok (case-insensitive, partial match)
        candidates = [d for d in raw.iterdir() if d.is_dir() and cls.lower() in d.name.lower()]
        if not candidates:
            print(f"⚠️  Tidak menemukan folder untuk kelas '{cls}' di {raw}")
            continue

        src_dir = candidates[0]
        images = find_images_in_class_dir(src_dir)
        if not images:
            print(f"⚠️  Tidak ada gambar di {src_dir} untuk {cls}")
            continue

        random.shuffle(images)

        n_val = max(1, int(len(images) * val_split))
        train_imgs = images[n_val:]
        val_imgs = images[:n_val]

        train_dir = proc / cls / "train"
        val_dir = proc / cls / "val"
        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        for img in train_imgs:
            dst = train_dir / img.name
            if not dst.exists():
                shutil.copy2(img, dst)  # atau os.link jika ingin hemat space

        for img in val_imgs:
            dst = val_dir / img.name
            if not dst.exists():
                shutil.copy2(img, dst)

        stats[cls] = {"train": len(train_imgs), "val": len(val_imgs), "total": len(images)}
        print(f"✅ {cls}: train={len(train_imgs)}, val={len(val_imgs)} (dari {src_dir.name})")

    print("\n=== Ringkasan Dataset ===")
    total_train = total_val = 0
    for cls, s in stats.items():
        print(f"{cls:8s} | train: {s['train']:5d} | val: {s['val']:5d} | total: {s['total']}")
        total_train += s["train"]
        total_val += s["val"]
    print(f"{'TOTAL':8s} | train: {total_train:5d} | val: {total_val:5d}")

    # Buat juga versi flat (untuk kompatibilitas training script sederhana)
    print("\nMembuat struktur flat juga (data/processed_flat/<kelas>/*) ...")
    flat_dir = proc.parent / "processed_flat"
    for cls in ETHNIC_CLASSES:
        (flat_dir / cls).mkdir(parents=True, exist_ok=True)
        for split in ["train", "val"]:
            for img in (proc / cls / split).glob("*"):
                dst = flat_dir / cls / img.name
                if not dst.exists():
                    shutil.copy2(img, dst)

    print(f"Struktur flat tersedia di: {flat_dir}")
    print("Sekarang kamu bisa jalankan training dengan --data_dir data/processed atau data/processed_flat")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="data/raw/indonesian_ethnic")
    parser.add_argument("--processed_dir", default="data/processed")
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_dataset(args.raw_dir, args.processed_dir, args.val_split, args.seed)
