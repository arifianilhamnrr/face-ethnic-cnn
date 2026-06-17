#!/usr/bin/env python3
"""
Buat subset FairFace 'Southeast Asian' sebagai proxy dataset etnis Indonesia.
Pengganti sementara saat Telkom University GDrive offline.

Usage:
    python scripts/build_fairface_southeast_asian.py
"""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAIRFACE_IMG = ROOT / "data/raw/fairface/images_padding0.25"
OUT = ROOT / "data/raw/fairface_southeast_asian"

def build_split(csv_path: Path, split_name: str):
    df = pd.read_csv(csv_path)
    sea = df[df["race"] == "Southeast Asian"].copy()
    out_split = OUT / split_name
    out_split.mkdir(parents=True, exist_ok=True)

    copied = missing = 0
    for _, row in sea.iterrows():
        src = FAIRFACE_IMG / row["file"]
        if not src.exists():
            # images zip extracts to train/ val/ subdirs sometimes
            for alt in FAIRFACE_IMG.rglob(row["file"]):
                src = alt
                break
        if not src.exists():
            missing += 1
            continue
        dst = out_split / row["file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        copied += 1

    meta = OUT / f"{split_name}_labels.csv"
    sea.to_csv(meta, index=False)
    print(f"  {split_name}: {copied} gambar (missing {missing}) → {out_split}")
    return copied

if __name__ == "__main__":
    print("Building FairFace Southeast Asian subset...")
    OUT.mkdir(parents=True, exist_ok=True)
    n_train = build_split(ROOT / "data/raw/fairface/fairface_label_train.csv", "train")
    n_val = build_split(ROOT / "data/raw/fairface/fairface_label_val.csv", "val")
    print(f"\nTotal: {n_train + n_val} gambar → {OUT}")
    print("Catatan: ini proxy regional, BUKAN label etnis Indonesia spesifik (Jawa/Sunda/dll).")