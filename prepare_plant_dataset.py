from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import zipfile
from pathlib import Path


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def extract_zip(zip_path: Path, raw_dir: Path) -> None:
    marker = raw_dir / ".extracted"
    if marker.exists():
        print(f"Raw plant dataset already extracted: {raw_dir}")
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


def find_dataset_root(raw_dir: Path) -> Path:
    candidates = [raw_dir / "Herbify-Dataset", raw_dir]
    for candidate in candidates:
        if candidate.exists() and any(p.is_dir() for p in candidate.iterdir()):
            return candidate
    raise FileNotFoundError(f"Could not find class folders under {raw_dir}")


def build_processed(raw_dir: Path, processed_dir: Path, validation_ratio: float, test_ratio: float, mode: str) -> dict:
    dataset_root = find_dataset_root(raw_dir)
    counts: dict[str, dict[str, int]] = {"train": {}, "validation": {}, "test": {}}
    rng = random.Random(42)

    for class_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        label = class_dir.name.strip()
        images = sorted(p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
        if len(images) < 3:
            print(f"Skipping {label}: not enough images")
            continue

        rng.shuffle(images)
        test_count = max(1, int(len(images) * test_ratio))
        validation_count = max(1, int(len(images) * validation_ratio))
        test_items = images[:test_count]
        validation_items = images[test_count:test_count + validation_count]
        train_items = images[test_count + validation_count:]

        for split, paths in {"train": train_items, "validation": validation_items, "test": test_items}.items():
            counts[split][label] = 0
            for index, src in enumerate(paths):
                dst = processed_dir / split / label / f"{index:05d}_{src.name}"
                link_or_copy(src, dst, mode)
                counts[split][label] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Herbify plant recognition dataset.")
    parser.add_argument("--zip", default="data/plant_archive.zip", help="Path to plant recognition zip")
    parser.add_argument("--raw-dir", default="data/plant_raw")
    parser.add_argument("--processed-dir", default="data/plant_processed")
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--mode", choices=["hardlink", "copy"], default="hardlink")
    args = parser.parse_args()

    zip_path = Path(args.zip)
    if not zip_path.exists():
        raise FileNotFoundError(f"Plant dataset zip not found: {zip_path}")

    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    extract_zip(zip_path, raw_dir)
    counts = build_processed(raw_dir, processed_dir, args.validation_ratio, args.test_ratio, args.mode)

    labels = sorted(set().union(*(set(v) for v in counts.values()))) if counts else []
    metadata = {"labels": labels, "counts": counts}
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Prepared plant dataset: {processed_dir}")
    print(f"Class count: {len(labels)}")
    for split, split_counts in counts.items():
        print(split, sum(split_counts.values()))


if __name__ == "__main__":
    main()
