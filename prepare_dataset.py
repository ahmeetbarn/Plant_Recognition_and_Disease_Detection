from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

from src.class_names import normalize_label


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def extract_zip(zip_path: Path, raw_dir: Path) -> None:
    marker = raw_dir / ".extracted"
    if marker.exists():
        print(f"Raw dataset already extracted: {raw_dir}")
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} to {raw_dir} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    marker.write_text("ok", encoding="utf-8")


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_processed(raw_dir: Path, processed_dir: Path, mode: str) -> dict:
    counts: dict[str, dict[str, int]] = {}
    split_aliases = {"Train": "train", "Validation": "validation", "Valid": "validation", "Test": "test"}

    for original_split, split in split_aliases.items():
        split_dir = raw_dir / original_split
        if not split_dir.exists():
            continue
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            label = normalize_label(class_dir.name)
            counts.setdefault(split, {}).setdefault(label, 0)
            for src in class_dir.rglob("*"):
                if not src.is_file():
                    continue
                if src.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                safe_name = f"{class_dir.name}_{src.name}".replace("/", "_").replace("\\", "_")
                dst = processed_dir / split / label / safe_name
                link_or_copy(src, dst, mode)
                counts[split][label] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the crop disease image dataset.")
    parser.add_argument("--zip", default="data/archive.zip", help="Path to archive.zip")
    parser.add_argument("--raw-dir", default="data/raw", help="Extraction directory")
    parser.add_argument("--processed-dir", default="data/processed", help="Processed dataset directory")
    parser.add_argument("--mode", choices=["hardlink", "copy"], default="hardlink")
    args = parser.parse_args()

    zip_path = Path(args.zip)
    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)

    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset zip not found: {zip_path}")

    extract_zip(zip_path, raw_dir)
    counts = build_processed(raw_dir, processed_dir, args.mode)

    labels = sorted(set().union(*(set(v) for v in counts.values()))) if counts else []
    metadata = {"labels": labels, "counts": counts}
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Prepared dataset: {processed_dir}")
    print(f"Class count: {len(labels)}")
    for split, split_counts in counts.items():
        print(split, sum(split_counts.values()))


if __name__ == "__main__":
    main()
