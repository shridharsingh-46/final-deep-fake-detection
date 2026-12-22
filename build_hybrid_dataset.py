"""
Hybrid Modern-AI + DF40 Dataset Builder
Combines:
  - Nano Banana 2.0 (Gemini-family) synthetic images (Thermostatic/frontier-synthetic-images-2026)
  - Diverse modern AI images & real human-captured photos (Parveshiiii/AI-vs-Real)
  - Deduplicated DF40 (stargan + starganv2) real & fake face portraits

Saves RGB JPEGs consistently (max side 512px, quality 90) to prevent format/compression
shortcuts, deduplicates strictly by SHA-256 across all splits, and writes balanced 70/15/15
train/validation/test splits into dataset/.
"""

import argparse
import hashlib
import io
import logging
import random
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow.parquet as pq
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import DATASET_DIR, RANDOM_SEED

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("build_hybrid_dataset")


def _normalize_image_to_jpeg(raw_bytes: bytes, max_side: int = 512, quality: int = 90) -> Tuple[bytes, str]:
    """Converts image bytes to normalized RGB JPEG and returns (jpeg_bytes, sha256_of_raw)."""
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if max(img.width, img.height) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        return buf.getvalue(), raw_hash


def _extract_parquet_images(
    parquet_path: Path,
    limit: int,
    prefix: str,
    seen_hashes: Set[str],
    seed: int = RANDOM_SEED,
    max_side: int = 512,
) -> List[Tuple[str, bytes]]:
    """Extracts up to `limit` unique normalized RGB JPEGs from a HF parquet shard."""
    pf = pq.ParquetFile(parquet_path)
    total = pf.metadata.num_rows
    indices = list(range(total))
    rng = random.Random(seed)
    rng.shuffle(indices)

    results: List[Tuple[str, bytes]] = []
    # Read in row groups for low memory footprint
    wanted = set(indices[: min(total, limit + 150)])
    global_idx = 0
    for rg in range(pf.num_row_groups):
        if len(results) >= limit:
            break
        table = pf.read_row_group(rg, columns=["image"])
        col = table["image"].to_pylist()
        for entry in col:
            cur_idx = global_idx
            global_idx += 1
            if cur_idx not in wanted or len(results) >= limit:
                continue
            raw_bytes = entry.get("bytes")
            if not raw_bytes:
                continue
            try:
                jpeg_bytes, raw_hash = _normalize_image_to_jpeg(raw_bytes, max_side=max_side)
            except Exception:
                continue
            if raw_hash in seen_hashes:
                continue
            seen_hashes.add(raw_hash)
            results.append((f"{prefix}_{cur_idx:05d}.jpg", jpeg_bytes))
    logger.info(f"Extracted {len(results)} unique images from {parquet_path.name} ({prefix})")
    return results


def _collect_existing_df40(
    dataset_dir: Path,
    label: str,
    limit_per_method: int,
    seen_hashes: Set[str],
    seed: int = RANDOM_SEED,
    max_side: int = 512,
) -> List[Tuple[str, bytes]]:
    """Collects balanced stargan & starganv2 images from existing deduplicated DF40 dataset."""
    by_method: Dict[str, List[Path]] = {"stargan": [], "starganv2": []}
    for p in sorted(dataset_dir.rglob(f"df40_*_{label}_*.jpg")):
        parts = p.stem.split("_")
        if len(parts) >= 4 and parts[1] in by_method:
            by_method[parts[1]].append(p)

    rng = random.Random(seed)
    results: List[Tuple[str, bytes]] = []
    for method, paths in sorted(by_method.items()):
        rng.shuffle(paths)
        taken = 0
        for p in paths:
            if taken >= limit_per_method:
                break
            try:
                jpeg_bytes, raw_hash = _normalize_image_to_jpeg(p.read_bytes(), max_side=max_side)
            except Exception:
                continue
            if raw_hash in seen_hashes:
                continue
            seen_hashes.add(raw_hash)
            results.append((p.name, jpeg_bytes))
            taken += 1
        logger.info(f"Collected {taken} DF40 {method} {label} images")
    return results


def _split_and_write(
    items: List[Tuple[str, bytes]],
    label: str,
    dest_dir: Path,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, int]:
    """Splits a source-homogeneous list into train/val/test and writes files."""
    rng = random.Random(seed)
    rng.shuffle(items)
    n = len(items)
    val_n = max(1, int(n * val_ratio))
    test_n = max(1, int(n * test_ratio))
    train_n = n - val_n - test_n

    splits = {
        "train": items[:train_n],
        "validation": items[train_n : train_n + val_n],
        "test": items[train_n + val_n :],
    }
    counts: Dict[str, int] = {}
    for split, entries in splits.items():
        out_dir = dest_dir / split / label
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, data in entries:
            (out_dir / fname).write_bytes(data)
        counts[split] = len(entries)
    return counts


def build_dataset(
    raw_dir: Path,
    dest_dir: Path = DATASET_DIR,
    df40_per_method_per_class: int = 250,
    nano_banana_count: int = 1000,
    modern_ai_count: int = 1000,
    real_photo_count: int = 2000,
    exclude_paths: List[Path] = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
):
    seen_hashes: Set[str] = set()
    # Explicitly exclude any held-out user test images by SHA-256
    for ep in exclude_paths or []:
        if ep.exists():
            seen_hashes.add(hashlib.sha256(ep.read_bytes()).hexdigest())
            logger.info(f"Excluded held-out test image hash: {ep.name}")

    # 1. Read DF40 subset from existing dataset/ BEFORE clearing it
    df40_real = _collect_existing_df40(
        dest_dir, "real", df40_per_method_per_class, seen_hashes, seed=seed
    )
    df40_fake = _collect_existing_df40(
        dest_dir, "fake", df40_per_method_per_class, seen_hashes, seed=seed
    )

    # 2. Extract Nano Banana 2.0 (Gemini-family) synthetic images
    nano_parquet = raw_dir / "data" / "train-qwen-nano-banana-2.0.parquet"
    nano_fake = _extract_parquet_images(
        nano_parquet, nano_banana_count, "nanobanana2_fake", seen_hashes, seed=seed
    )

    # 3. Extract Parveshiiii modern AI (shard 1, binary_label=0) and real photos (shard 0, binary_label=1)
    ai_parquet = raw_dir / "data" / "train-00001-of-00005.parquet"
    modern_ai = _extract_parquet_images(
        ai_parquet, modern_ai_count, "modernai_fake", seen_hashes, seed=seed
    )

    real_parquet = raw_dir / "data" / "train-00000-of-00005.parquet"
    real_photos = _extract_parquet_images(
        real_parquet, real_photo_count, "realphoto_real", seen_hashes, seed=seed
    )

    # Clear existing split files safely (works inside OneDrive)
    for split in ("train", "validation", "test"):
        for cls in ("real", "fake"):
            cls_dir = dest_dir / split / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for f in cls_dir.iterdir():
                if f.is_file():
                    f.unlink()

    # Stratify each source into train/val/test so every split represents every generator
    totals = {s: {"real": 0, "fake": 0} for s in ("train", "validation", "test")}
    source_groups = [
        ("df40_real", "real", df40_real),
        ("real_photos", "real", real_photos),
        ("df40_fake", "fake", df40_fake),
        ("nano_banana_2", "fake", nano_fake),
        ("modern_ai", "fake", modern_ai),
    ]
    for gname, label, items in source_groups:
        c = _split_and_write(items, label, dest_dir, val_ratio, test_ratio, seed)
        for s in totals:
            totals[s][label] += c[s]
        logger.info(f"  {gname:<14} ({label}): train={c['train']}, val={c['validation']}, test={c['test']}")

    logger.info("Final balanced hybrid dataset:")
    for s in ("train", "validation", "test"):
        logger.info(f"  {s:<10}: real={totals[s]['real']}, fake={totals[s]['fake']}")


def main():
    parser = argparse.ArgumentParser(description="Build hybrid DF40 + modern AI (Nano Banana 2.0) dataset")
    parser.add_argument("--raw_dir", type=str, required=True)
    parser.add_argument("--dest_dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args()
    build_dataset(
        raw_dir=Path(args.raw_dir),
        dest_dir=Path(args.dest_dir),
        exclude_paths=[Path(p) for p in args.exclude],
    )


if __name__ == "__main__":
    main()
