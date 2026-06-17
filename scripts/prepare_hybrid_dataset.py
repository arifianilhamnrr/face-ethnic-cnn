#!/usr/bin/env python3
"""
Gabungkan IMSFD (gender) + FairFace Southeast Asian → dataset hybrid.

Kelas:
  - Male, Female          (IMSFD — wajah Indonesia)
  - Southeast_Asian       (FairFace — proxy regional)

Struktur:
    data/processed/hybrid/{train,val}/{class}/*

Usage:
    python scripts/prepare_hybrid_dataset.py
    python scripts/prepare_hybrid_dataset.py --link
"""
import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMSFD_RAW = ROOT / "data/raw/imsfd/IMSFD"
FF_TRAIN = ROOT / "data/raw/fairface_southeast_asian/train"
FF_VAL = ROOT / "data/raw/fairface_southeast_asian/val"
OUT = ROOT / "data/processed/hybrid"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FF_CLASS = "Southeast_Asian"


def place(src: Path, dst: Path, use_link: bool) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return False
    if use_link:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)
    return True


def add_imsfd(imsfd_raw: Path, out: Path, use_link: bool) -> dict:
    stats = {"train": {"Male": 0, "Female": 0}, "val": {"Male": 0, "Female": 0}}
    mapping = [("Train", "train"), ("Test", "val")]
    for raw_split, out_split in mapping:
        for gender in ("Male", "Female"):
            src_dir = imsfd_raw / raw_split / gender
            if not src_dir.is_dir():
                continue
            for i, img in enumerate(sorted(src_dir.rglob("*"))):
                if not img.is_file() or img.suffix.lower() not in EXTS:
                    continue
                dst = out / out_split / gender / f"imsfd_{i:06d}{img.suffix.lower()}"
                if place(img, dst, use_link):
                    stats[out_split][gender] += 1
    return stats


def add_fairface(out: Path, use_link: bool) -> dict:
    stats = {"train": 0, "val": 0}
    for split, src_root in [("train", FF_TRAIN), ("val", FF_VAL)]:
        if not src_root.is_dir():
            continue
        for i, img in enumerate(sorted(src_root.rglob("*"))):
            if not img.is_file() or img.suffix.lower() not in EXTS:
                continue
            dst = out / split / FF_CLASS / f"ffsea_{i:06d}{img.suffix.lower()}"
            if place(img, dst, use_link):
                stats[split] += 1
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=str(OUT))
    parser.add_argument("--link", action="store_true")
    args = parser.parse_args()

    out = Path(args.out_dir)

    if out.exists():
        shutil.rmtree(out)

    print("Building hybrid dataset (IMSFD gender + FairFace SEA)...")
    imsfd = add_imsfd(IMSFD_RAW, out, args.link)
    ff = add_fairface(out, args.link)

    print("\n=== Hybrid Dataset ===")
    print("Classes: Male, Female, Southeast_Asian")
    for split in ("train", "val"):
        m, f = imsfd[split]["Male"], imsfd[split]["Female"]
        sea = ff[split]
        print(f"{split:5s} | Male={m:5d} | Female={f:5d} | SEA={sea:5d} | total={m+f+sea}")
    print(f"\nOutput: {out}")
    print(f"Train:  python src/train.py --data_dir {out} --epochs 25 --save_path checkpoints/hybrid_model.pth")


if __name__ == "__main__":
    main()