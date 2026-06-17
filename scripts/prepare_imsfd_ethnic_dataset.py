#!/usr/bin/env python3
"""
Siapkan IMSFD dengan label etnis dari metadata Mendeley.

Sumber gambar (prioritas):
  1. data/raw/imsfd/IMSFD/          (mirror Kaggle, sudah ada)
  2. data/raw/imsfd/mendeley_meta/  (extract zip Mendeley)

Metadata etnis:
  - CSV/XLSX di dalam zip Mendeley, atau
  - --metadata path manual, atau
  - --ethnicity_map JSON: {"A1": "Jawa", "A2": "Sunda", ...}
    (folder kode di struktur Mendeley: IMSFD/A1/training/<NIM>/...)

Output:
  data/processed/imsfd_ethnic/{train,val}/{Banjar,Bugis,Jawa,Melayu,Sunda,...}/*.jpg

Usage:
  python scripts/prepare_imsfd_ethnic_dataset.py
  python scripts/prepare_imsfd_ethnic_dataset.py --link
  python scripts/prepare_imsfd_ethnic_dataset.py --metadata path/to/labels.xlsx
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_RAW = ROOT / "data/raw/imsfd/IMSFD"
MENDELEY_ZIP = ROOT / "data/raw/imsfd/mendeley_meta/imsfd_mendeley.zip"
MENDELEY_EXTRACT = ROOT / "data/raw/imsfd/mendeley_extracted"
DEFAULT_MAP = ROOT / "data/raw/imsfd/ethnicity_map.json"
OUT = ROOT / "data/processed/imsfd_ethnic"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

STUDENT_ID_RE = re.compile(r"(?:tr_|te_)?(\d{11})")
SPLIT_MAP = {
    "train": {"train", "training", "Train"},
    "val": {"test", "testing", "Test"},
}


def log(msg: str) -> None:
    print(msg, flush=True)


def read_table(path: Path) -> list[dict]:
    import pandas as pd

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df.to_dict(orient="records")


def find_metadata_files(search_dirs: list[Path]) -> list[Path]:
    found = []
    for d in search_dirs:
        if not d.is_dir():
            continue
        for ext in ("*.csv", "*.xlsx", "*.xls"):
            found.extend(d.rglob(ext))
    # Prioritaskan nama yang mengandung metadata/label/etnis
    def score(p: Path) -> int:
        n = p.name.lower()
        s = 0
        for kw in ("metadata", "label", "etnis", "ethnic", "student", "nim", "data"):
            if kw in n:
                s += 2
        if "imsfd" in n:
            s += 1
        return -s

    return sorted(found, key=score)


def normalize_ethnicity(value: str, code_map: dict[str, str]) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "unknown"}:
        return None
    if text in code_map:
        return code_map[text]
    # Capitalize first letter for consistency
    return text[:1].upper() + text[1:].lower() if text.islower() else text


def load_ethnicity_map(path: Path | None) -> dict[str, str]:
    if path and path.is_file():
        data = json.loads(path.read_text())
        return {str(k): str(v) for k, v in data.items()}
    if DEFAULT_MAP.is_file():
        data = json.loads(DEFAULT_MAP.read_text())
        return {str(k): str(v) for k, v in data.items()}
    return {}


def parse_metadata_rows(rows: list[dict], code_map: dict[str, str]) -> dict[str, str]:
    """Return student_id -> ethnicity."""
    if not rows:
        return {}

    keys = set(rows[0].keys())
    id_cols = [c for c in keys if any(k in c for k in ("nim", "student", "id", "subject"))]
    eth_cols = [c for c in keys if any(k in c for k in ("etnis", "ethnic", "suku", "race", "tribe", "kelompok", "group", "label"))]
    code_cols = [c for c in keys if c in {"a1", "code", "folder", "kode", "category", "class"} or re.fullmatch(r"a\d+", c)]

    id_col = id_cols[0] if id_cols else None
    eth_col = eth_cols[0] if eth_cols else None
    code_col = code_cols[0] if code_cols else None

    if not id_col:
        raise SystemExit(f"Tidak menemukan kolom student ID di metadata. Kolom: {sorted(keys)}")

    mapping: dict[str, str] = {}
    for row in rows:
        sid = str(row.get(id_col, "")).strip()
        if not sid:
            continue
        sid = re.sub(r"\D", "", sid)
        if len(sid) < 8:
            continue

        ethnic = None
        if eth_col:
            ethnic = normalize_ethnicity(row.get(eth_col), code_map)
        elif code_col:
            ethnic = normalize_ethnicity(row.get(code_col), code_map)
        if ethnic:
            mapping[sid] = ethnic
    return mapping


def extract_mendeley_zip(zip_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / ".extracted"
    if marker.is_file():
        return out_dir
    log(f"Extract Mendeley zip → {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    marker.write_text("ok\n")
    return out_dir


def infer_from_mendeley_folders(mendeley_root: Path, code_map: dict[str, str]) -> dict[str, str]:
    """Gunakan struktur IMSFD/<KODE>/<split>/<NIM>/ jika metadata tidak ada."""
    mapping: dict[str, str] = {}
    for imsfd in mendeley_root.rglob("IMSFD"):
        if not imsfd.is_dir():
            continue
        for code_dir in imsfd.iterdir():
            if not code_dir.is_dir():
                continue
            code = code_dir.name
            ethnic = code_map.get(code, code)
            for split_dir in code_dir.iterdir():
                if not split_dir.is_dir():
                    continue
                for student_dir in split_dir.iterdir():
                    if student_dir.is_dir() and student_dir.name.isdigit():
                        mapping[student_dir.name] = ethnic
    return mapping


def infer_from_mendeley_zip(zip_path: Path, code_map: dict[str, str]) -> dict[str, str]:
    """Bangun NIM→etnis dari listing zip (tanpa extract penuh)."""
    mapping: dict[str, str] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            parts = name.split("/")
            for i, part in enumerate(parts):
                if part != "IMSFD" or i + 1 >= len(parts):
                    continue
                code = parts[i + 1]
                ethnic = code_map.get(code, code)
                for j in range(i + 2, len(parts)):
                    sid = parts[j]
                    if sid.isdigit() and len(sid) >= 10:
                        mapping[sid] = ethnic
                        break
    return mapping


def collect_kaggle_images(raw: Path) -> list[tuple[Path, str, str]]:
    """(path, split, student_id)"""
    items = []
    for split_name, aliases in SPLIT_MAP.items():
        for alias in aliases:
            base = raw / alias
            if not base.is_dir():
                continue
            for gender_dir in base.iterdir():
                if not gender_dir.is_dir():
                    continue
                for student_dir in gender_dir.iterdir():
                    if not student_dir.is_dir():
                        continue
                    sid = student_dir.name
                    for img in student_dir.rglob("*"):
                        if img.is_file() and img.suffix.lower() in EXTS:
                            items.append((img, split_name, sid))
    return items


def place_file(src: Path, dst: Path, use_link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if use_link:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kaggle_dir", default=str(KAGGLE_RAW))
    parser.add_argument("--mendeley_zip", default=str(MENDELEY_ZIP))
    parser.add_argument("--mendeley_extract", default=str(MENDELEY_EXTRACT))
    parser.add_argument("--metadata", default="", help="CSV/XLSX metadata etnis")
    parser.add_argument("--ethnicity_map", default=str(DEFAULT_MAP))
    parser.add_argument("--out_dir", default=str(OUT))
    parser.add_argument("--link", action="store_true")
    parser.add_argument("--min_per_class", type=int, default=10)
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Split val per NIM jika folder Test Kaggle tanpa label")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    kaggle_dir = Path(args.kaggle_dir)
    mendeley_zip = Path(args.mendeley_zip)
    mendeley_extract = Path(args.mendeley_extract)
    out_dir = Path(args.out_dir)
    code_map = load_ethnicity_map(Path(args.ethnicity_map) if args.ethnicity_map else None)

    search_dirs = [mendeley_extract, ROOT / "data/raw/imsfd/mendeley_meta"]
    zip_valid = False
    if mendeley_zip.is_file():
        try:
            with zipfile.ZipFile(mendeley_zip, "r") as zf:
                zf.testzip()
            zip_valid = True
        except (zipfile.BadZipFile, OSError) as e:
            log(f"⚠️  Zip Mendeley belum lengkap/valid: {e}")

    meta_path = Path(args.metadata) if args.metadata else None
    if meta_path and meta_path.is_file():
        meta_files = [meta_path]
    else:
        meta_files = find_metadata_files(search_dirs)

    student_ethnic: dict[str, str] = {}
    if meta_files:
        log(f"Metadata: {meta_files[0]}")
        rows = read_table(meta_files[0])
        student_ethnic = parse_metadata_rows(rows, code_map)
        log(f"Mapping dari metadata: {len(student_ethnic)} student")
    elif zip_valid:
        student_ethnic = infer_from_mendeley_zip(mendeley_zip, code_map)
        log(f"Mapping dari zip Mendeley (A1/A2/B1): {len(student_ethnic)} student")
    elif mendeley_extract.is_dir():
        student_ethnic = infer_from_mendeley_folders(mendeley_extract, code_map)
        log(f"Mapping dari folder Mendeley (A1..): {len(student_ethnic)} student")
        if student_ethnic and any(k.startswith("A") for k in set(student_ethnic.values())):
            log("⚠️  ethnicity_map.json belum diisi — label masih kode A1/A2. Edit data/raw/imsfd/ethnicity_map.json")

    if not student_ethnic:
        raise SystemExit(
            "Tidak ada mapping etnis. Butuh zip Mendeley lengkap + metadata, "
            "atau isi data/raw/imsfd/ethnicity_map.json"
        )

    if not kaggle_dir.is_dir():
        raise SystemExit(f"Gambar Kaggle tidak ditemukan: {kaggle_dir}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    items: list[tuple[Path, str, str]] = []
    for img, split, sid in collect_kaggle_images(kaggle_dir):
        items.append((img, split, sid))

    has_val = any(split == "val" for _, split, _ in items)
    if not has_val and items:
        rng = random.Random(args.seed)
        by_student: dict[str, list[tuple[Path, str, str]]] = defaultdict(list)
        for row in items:
            by_student[row[2]].append(row)
        students = sorted(by_student)
        n_val = max(1, int(round(len(students) * args.val_ratio)))
        val_students = set(rng.sample(students, min(n_val, len(students))))
        log(f"Kaggle Test tanpa NIM → split val per mahasiswa: {len(val_students)}/{len(students)} NIM")
        rebucketed: list[tuple[Path, str, str]] = []
        for sid, rows in by_student.items():
            bucket = "val" if sid in val_students else "train"
            for img, _, _ in rows:
                rebucketed.append((img, bucket, sid))
        items = rebucketed

    stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    skipped = 0
    for img, split, sid in items:
        ethnic = student_ethnic.get(sid)
        if not ethnic:
            skipped += 1
            continue
        safe_eth = re.sub(r"[^\w\-]+", "_", ethnic)
        dst = out_dir / split / safe_eth / f"{split}_{safe_eth}_{sid}_{img.stem}{img.suffix.lower()}"
        place_file(img, dst, args.link)
        stats[split][safe_eth] += 1

    log("\n=== Ringkasan IMSFD Etnis ===")
    classes = sorted({c for split in stats for c in stats[split]})
    for split in ("train", "val"):
        row = stats.get(split, {})
        total = sum(row.values())
        detail = " | ".join(f"{c}={row.get(c, 0)}" for c in classes)
        log(f"{split:5s} | {detail} | total={total}")
    log(f"skipped (tanpa label etnis): {skipped}")
    log(f"\nTraining:\n  PYTHONPATH={ROOT} python src/train.py --data_dir {out_dir} --epochs 20 --save_path checkpoints/imsfd_ethnic.pth")


if __name__ == "__main__":
    main()