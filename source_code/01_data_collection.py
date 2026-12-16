"""
Step 1: Data Collection
========================
Downloads the AIM-500 (Automatic Image Matting) dataset for training
the background removal model.

Dataset: AIM-500
- 500 natural images with pixel-level foreground/background alpha mattes
- Source: https://github.com/nicolefinnie/datasets-aim500
- Each image has: original photo + alpha matte (transparency mask)

Alternative datasets that can be used:
- Distinctions-646: https://github.com/wukaoliu/Distinctions-646
- P3M-10k: https://github.com/JizhiziLi/P3M

Directory structure after download:
    data/
    ├── raw/
    │   ├── images/        # Original RGB images
    │   └── masks/         # Alpha matte masks (grayscale)
    └── metadata.csv       # File index
"""

import os
import sys
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGES_DIR = RAW_DIR / "images"
MASKS_DIR = RAW_DIR / "masks"

# AIM-500 dataset URL (hosted on GitHub)
DATASET_URL = "https://github.com/nicolefinnie/datasets-aim500/archive/refs/heads/master.zip"
DATASET_NAME = "AIM-500"

# Number of images to use (set to -1 for all)
NUM_IMAGES = -1


def download_file(url, dest_path):
    """Download a file with progress bar."""
    print(f"Downloading from {url}...")
    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024 * 1024  # 1 MB

    with open(dest_path, 'wb') as f, tqdm(
        total=total_size, unit='MB', unit_scale=True, desc="Downloading"
    ) as pbar:
        for data in response.iter_content(block_size):
            f.write(data)
            pbar.update(len(data))

    print(f"Downloaded to {dest_path}")


def extract_zip(zip_path, extract_dir):
    """Extract a ZIP file."""
    print(f"Extracting {zip_path} to {extract_dir}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print("Extraction complete.")


def organize_aim500(extracted_dir):
    """Copy matching original/mask pairs from the released AIM-500 layout."""
    import shutil

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)

    original_dir = extracted_dir / "original"
    mask_dir = extracted_dir / "mask"
    if not original_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Expected AIM-500 'original' and 'mask' folders under {extracted_dir}; "
            "check the extracted dataset path."
        )

    mask_by_stem = {path.stem: path for path in mask_dir.rglob("*") if path.is_file()}
    pairs = []
    for image_path in sorted(path for path in original_dir.rglob("*") if path.is_file()):
        mask_path = mask_by_stem.get(image_path.stem)
        if mask_path:
            pairs.append((image_path, mask_path))

    if NUM_IMAGES > 0:
        pairs = pairs[:NUM_IMAGES]
    for image_path, mask_path in pairs:
        shutil.copy2(image_path, IMAGES_DIR / image_path.name)
        shutil.copy2(mask_path, MASKS_DIR / mask_path.name)

    print(f"Organized {len(pairs)} matched image/mask pairs into {IMAGES_DIR} and {MASKS_DIR}")
    if not pairs:
        raise RuntimeError(f"No matching original/mask filenames found under {extracted_dir}")


def generate_metadata():
    """Generate metadata.csv with image-mask pairs."""
    import csv

    image_files = sorted([f.name for f in IMAGES_DIR.iterdir() if f.suffix.lower() in ['.png', '.jpg', '.jpeg']])
    mask_files = {f.stem: f.name for f in MASKS_DIR.iterdir() if f.is_file()}
    metadata_path = DATA_DIR / "metadata.csv"

    with open(metadata_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_path', 'mask_path', 'split'])

        import random
        random.seed(42)
        random.shuffle(image_files)

        n = len(image_files)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)

        for i, img_name in enumerate(image_files):
            base = Path(img_name).stem
            mask_name = mask_files.get(base)
            if not mask_name:
                continue
            mask_path = f"{mask_name}"

            if i < n_train:
                split = 'train'
            elif i < n_train + n_val:
                split = 'val'
            else:
                split = 'test'

            writer.writerow([img_name, mask_path, split])

    print(f"Generated metadata.csv with {n} entries")
    print(f"  Train: {n_train}, Val: {n_val}, Test: {n - n_train - n_val}")


def main():
    print("=" * 60)
    print("Step 1: Data Collection")
    print("=" * 60)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "AIM-500.zip"
    extracted_dir = DATA_DIR / "AIM-500"

    # Download dataset
    if not zip_path.exists():
        download_file(DATASET_URL, zip_path)
    else:
        print(f"ZIP file already exists: {zip_path}")

    # Extract
    if not extracted_dir.exists():
        extract_zip(zip_path, DATA_DIR)
    if not extracted_dir.exists():
        raise FileNotFoundError(f"Extracted AIM-500 folder not found: {extracted_dir}")

    # Organize
    if not IMAGES_DIR.exists() or len(list(IMAGES_DIR.iterdir())) == 0:
        organize_aim500(extracted_dir)
    else:
        print(f"Data already organized in {IMAGES_DIR}")

    # Generate metadata
    generate_metadata()

    # Summary
    n_images = len(list(IMAGES_DIR.iterdir())) if IMAGES_DIR.exists() else 0
    n_masks = len(list(MASKS_DIR.iterdir())) if MASKS_DIR.exists() else 0
    if n_images == 0 or n_masks == 0:
        raise RuntimeError("Dataset collection produced no images or masks; check dataset layout.")
    print(f"\nDataset Summary:")
    print(f"  Images: {n_images}")
    print(f"  Masks:  {n_masks}")
    print(f"  Location: {RAW_DIR}")


if __name__ == '__main__':
    main()
