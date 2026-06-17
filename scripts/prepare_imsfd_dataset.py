#!/usr/bin/env python3
"""
Siapkan IMSFD untuk training CNN.

Tanpa metadata etnis Mendeley, label sementara = gender (Male/Female).
Struktur output:
    data/processed/imsfd_gender/{train,val}/{Male,Female}/*.jpg

Usage:
    python scripts/prepare_imsfd_dataset.py
    python scripts/prepare_imsfd_dataset.py --link   # symlink (hemat disk)
"""
import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/imsfd/IMSFD"
OUT = ROOT / "data/processed/imsfd_gender"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(src_dir: Path):
    for p in src_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in EXTS:
            yield p


def place_image(src: Path, dst: Path, use_link: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return False
    if use_link:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)
    return True


def build_split(raw: Path, out: Path, raw_split: str, out_split: str, use_link: bool) -> dict:
    stats = {"Male": 0, "Female": 0}
    for gender in ("Male", "Female"):
        src_gender = raw / raw_split / gender
        if not src_gender.is_dir():
            continue
        for i, img in enumerate(collect_images(src_gender)):
            dst = out / out_split / gender / f"{raw_split.lower()}_{gender.lower()}_{i:06d}{img.suffix.lower()}"
            if place_image(img, dst, use_link):
                stats[gender] += 1
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default=str(RAW))
    parser.add_argument("--out_dir", default=str(OUT))
    parser.add_argument("--link", action="store_true", help="Use symlinks instead of copy")
    args = parser.parse_args()

    raw = Path(args.raw_dir)
    out = Path(args.out_dir)

    if not raw.is_dir():
        raise SystemExit(f"IMSFD raw tidak ditemukan: {raw}")

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    print(f"IMSFD → {out} ({'symlink' if args.link else 'copy'})")
    train_stats = build_split(raw, out, "Train", "train", args.link)
    val_stats = build_split(raw, out, "Test", "val", args.link)

    print("\n=== Ringkasan IMSFD (label: gender) ===")
    for split, stats in [("train", train_stats), ("val", val_stats)]:
        total = sum(stats.values())
        print(f"{split:5s} | Male={stats['Male']:5d} | Female={stats['Female']:5d} | total={total}")
    print(f"\nTraining: python src/train.py --data_dir {out} --epochs 20 --save_path checkpoints/imsfd_gender.pth")


if __name__ == "__main__":
    main()