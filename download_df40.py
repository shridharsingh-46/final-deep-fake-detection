"""
DF40 Dataset Downloader & Leakage-Free Organizer
Downloads selected forgery subsets from the DF40 Hugging Face mirror
(ManhQuangAI/df-40-test-full) and organizes matched real/fake face images
into dataset/train, dataset/validation, and dataset/test splits with strict
identity/source-ID grouping to prevent data leakage across splits.

Origin paper: DF40: Toward Next-Generation Deepfake Detection (NeurIPS 2024)
Official repo: https://github.com/YZY-stack/DF40
"""

import argparse
import io
import logging
import random
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import DATASET_DIR, RANDOM_SEED

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("download_df40")

DF40_REPO_ID = "ManhQuangAI/df-40-test-full"
DEFAULT_METHODS = ["stargan", "starganv2"]
AVAILABLE_COMPACT_METHODS = {
    "stargan": "stargan.zip",           # ~34 MB (real + fake, 3,968 imgs)
    "starganv2": "starganv2.zip",       # ~39 MB (real + fake, 4,000 imgs)
    "styleclip": "styleclip.zip",       # ~238 MB
    "collabdiff": "CollabDiff.zip",     # ~354 MB
    "deepfacelab": "deepfacelab.zip",   # ~370 MB
    "whichfaceisreal": "whichfaceisreal.zip",  # ~818 MB
}


def _classify_zip_entry(entry_name: str) -> Tuple[str, str]:
    """
    Returns (label, source_id) for an image entry inside a DF40 method zip.
    label is 'real', 'fake', or '' if unrecognized.
    """
    lower = entry_name.lower()
    if entry_name.endswith("/") or not lower.endswith((".jpg", ".jpeg", ".png")):
        return "", ""

    parts = [p.lower() for p in entry_name.split("/")]
    stem = Path(entry_name).stem

    if "real" in parts[:-1]:
        return "real", stem
    if "fake" in parts[:-1]:
        return "fake", stem
    return "", ""


def download_and_organize_df40(
    methods: List[str] = DEFAULT_METHODS,
    dest_dir: Path = DATASET_DIR,
    staging_dir: Path = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
    clear_existing: bool = True,
    max_ids: int = 0,
) -> Dict[str, Dict[str, int]]:
    """
    Downloads DF40 method zip archives and extracts them into balanced
    train/validation/test splits grouped by source image ID.
    """
    if staging_dir is None:
        staging_dir = dest_dir.parent / ".df40_cache"
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Resolve zip paths
    zip_files: List[Tuple[str, Path]] = []
    for method in methods:
        key = method.lower()
        filename = AVAILABLE_COMPACT_METHODS.get(key, f"{method}.zip")
        existing = staging_dir / filename
        if existing.exists():
            logger.info(f"Using cached archive: {existing}")
            zip_files.append((key, existing))
        else:
            logger.info(f"Downloading {filename} from {DF40_REPO_ID}...")
            downloaded = hf_hub_download(
                repo_id=DF40_REPO_ID,
                filename=filename,
                repo_type="dataset",
                local_dir=str(staging_dir),
            )
            zip_files.append((key, Path(downloaded)))

    # Index all unique (by SHA-256) entries grouped by (method, source_id)
    # so identical re-numbered files inside DF40 zips are never duplicated or leaked across splits.
    seen_hashes = set()
    records_by_group: Dict[str, List[Tuple[str, Path, str, str]]] = {}
    dup_count = 0
    corrupt_count = 0
    import hashlib

    for method, zpath in zip_files:
        with zipfile.ZipFile(zpath) as zf:
            count_real = 0
            count_fake = 0
            for name in sorted(zf.namelist()):
                label, source_id = _classify_zip_entry(name)
                if not label:
                    continue
                try:
                    raw_bytes = zf.read(name)
                    with Image.open(io.BytesIO(raw_bytes)) as img:
                        img.verify()
                except Exception as exc:
                    corrupt_count += 1
                    logger.warning(f"Skipped corrupt entry {method}/{name}: {exc}")
                    continue

                digest = hashlib.sha256(raw_bytes).hexdigest()
                if digest in seen_hashes:
                    dup_count += 1
                    continue
                seen_hashes.add(digest)

                group_key = f"{method}:{source_id}"
                records_by_group.setdefault(group_key, []).append((method, zpath, name, label))
                if label == "real":
                    count_real += 1
                else:
                    count_fake += 1
            logger.info(f"Indexed unique {method}: {count_real} real, {count_fake} fake images")

    logger.info(f"Deduplication skipped {dup_count} exact duplicates and {corrupt_count} corrupt files.")

    # Stratify split by method so train/val/test all contain balanced stargan & starganv2 pairs
    rng = random.Random(seed)
    groups_by_method: Dict[str, List[str]] = {}
    for gk in sorted(records_by_group.keys()):
        method_name = gk.split(":", 1)[0]
        groups_by_method.setdefault(method_name, []).append(gk)

    split_map: Dict[str, str] = {}
    for method_name, gkeys in sorted(groups_by_method.items()):
        rng.shuffle(gkeys)
        if max_ids and max_ids < len(gkeys):
            gkeys = gkeys[:max_ids]
            logger.info(f"Subsampled {method_name} to {len(gkeys)} unique groups.")
        total_g = len(gkeys)
        val_c = max(1, int(total_g * val_ratio))
        test_c = max(1, int(total_g * test_ratio))
        train_c = total_g - val_c - test_c
        for gk in gkeys[:train_c]:
            split_map[gk] = "train"
        for gk in gkeys[train_c : train_c + val_c]:
            split_map[gk] = "validation"
        for gk in gkeys[train_c + val_c :]:
            split_map[gk] = "test"

    if clear_existing and dest_dir.exists():
        for split in ("train", "validation", "test"):
            for cls in ("real", "fake"):
                cls_path = dest_dir / split / cls
                if cls_path.exists():
                    for existing_file in cls_path.iterdir():
                        if existing_file.is_file():
                            existing_file.unlink()
        logger.info(f"Cleared previous files in {dest_dir} splits")

    for split in ("train", "validation", "test"):
        for cls in ("real", "fake"):
            (dest_dir / split / cls).mkdir(parents=True, exist_ok=True)

    counts = {s: {"real": 0, "fake": 0} for s in ("train", "validation", "test")}

    for method, zpath in zip_files:
        with zipfile.ZipFile(zpath) as zf:
            for gk, split in split_map.items():
                if not gk.startswith(f"{method}:"):
                    continue
                for rec_method, rec_zpath, name, label in records_by_group[gk]:
                    if rec_method != method:
                        continue
                    source_id = gk.split(":", 1)[1]
                    out_name = f"df40_{method}_{label}_{source_id}.jpg"
                    out_path = dest_dir / split / label / out_name
                    out_path.write_bytes(zf.read(name))
                    counts[split][label] += 1

    logger.info(
        f"DF40 extraction complete (skipped duplicates: {dup_count}, skipped corrupt: {corrupt_count})"
    )
    for split in ("train", "validation", "test"):
        logger.info(
            f"  {split:<10}: real={counts[split]['real']}, fake={counts[split]['fake']}"
        )
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Download and organize DF40 deepfake dataset subsets into dataset/"
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=DEFAULT_METHODS,
        help=f"DF40 method archives to include (default: {' '.join(DEFAULT_METHODS)})",
    )
    parser.add_argument(
        "--dest_dir",
        type=str,
        default=str(DATASET_DIR),
        help="Destination dataset root directory",
    )
    parser.add_argument(
        "--staging_dir",
        type=str,
        default=None,
        help="Directory to cache downloaded DF40 zip archives",
    )
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--max_ids",
        type=int,
        default=0,
        help="Optional cap on unique source IDs (0 = keep all)",
    )
    parser.add_argument(
        "--keep_existing",
        action="store_true",
        help="Keep existing files in dataset/ instead of replacing splits",
    )

    args = parser.parse_args()
    download_and_organize_df40(
        methods=args.methods,
        dest_dir=Path(args.dest_dir),
        staging_dir=Path(args.staging_dir) if args.staging_dir else None,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        clear_existing=not args.keep_existing,
        max_ids=args.max_ids,
    )


if __name__ == "__main__":
    main()
