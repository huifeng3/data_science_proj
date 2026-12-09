"""
Step 2: Data Preprocessing & Augmentation
==========================================
Preprocesses the AIM-500 dataset for training the U-Net model:
1. Resize images to uniform size (512x512)
2. Generate binary masks from alpha mattes
3. Apply data augmentation (flips, rotations, color jitter)
4. Create PyTorch Dataset and DataLoader
5. Visualize sample augmented data

Outputs:
    data/
    ├── processed/
    │   ├── train_images/    # Augmented training images
    │   ├── train_masks/     # Corresponding binary masks
    │   ├── val_images/      # Validation images
    │   └── val_masks/       # Validation masks
    └── sample_augmentations.png  # Visualization of augmentations
"""

import os
import sys
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

IMAGE_SIZE = 512  # Target size for all images
AUGMENTATION_FACTOR = 3  # How many augmented versions per original image

# ImageNet normalization stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class IDPhotoDataset(Dataset):
    """
    PyTorch Dataset for ID photo background removal.

    Loads image-mask pairs and applies transformations.
    """

    def __init__(self, image_dir, mask_dir, metadata_file, split='train', augment=True):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.augment = augment and (split == 'train')

        # Parse metadata
        import csv
        self.samples = []
        with open(metadata_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['split'] == split:
                    self.samples.append({
                        'image': row['image_path'],
                        'mask': row['mask_path']
                    })

        # Define transforms
        if self.augment:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

        self.mask_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image
        img_path = self.image_dir / sample['image']
        image = Image.open(img_path).convert('RGB')

        # Load mask
        mask_path = self.mask_dir / sample['mask']
        mask = Image.open(mask_path).convert('L')  # Grayscale

        # Apply transforms
        image = self.transform(image)
        mask = self.mask_transform(mask)

        # Binarize mask: >0.5 = foreground (person)
        mask = (mask > 0.5).float()

        return image, mask


class AugmentedIDPhotoDataset(Dataset):
    """
    Creates augmented versions of the training data.
    For each original image, generates AUGMENTATION_FACTOR augmented copies.
    """

    def __init__(self, base_dataset, augmentation_factor=3):
        self.base_dataset = base_dataset
        self.augmentation_factor = augmentation_factor

        # Custom augmentation transforms (applied per-iteration)
        self.augmentations = [
            transforms.Compose([
                transforms.RandomHorizontalFlip(p=1.0),
            ]),
            transforms.Compose([
                transforms.RandomRotation(degrees=(10, 20)),
            ]),
            transforms.Compose([
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
            ]),
            transforms.Compose([
                transforms.RandomVerticalFlip(p=1.0),
            ]),
            transforms.Compose([
                transforms.RandomAffine(degrees=0, translate=(0.15, 0.15)),
            ]),
        ]

    def __len__(self):
        return len(self.base_dataset) * self.augmentation_factor

    def __getitem__(self, idx):
        base_idx = idx // self.augmentation_factor
        aug_idx = idx % self.augmentation_factor

        # Get base tensor image (already normalized)
        image, mask = self.base_dataset[base_idx]

        # Undo normalization for augmentation
        image_unnorm = image.clone()
        for i in range(3):
            image_unnorm[i] = image_unnorm[i] * IMAGENET_STD[i] + IMAGENET_MEAN[i]
        image_unnorm = torch.clamp(image_unnorm, 0, 1)

        # Apply random augmentation in tensor space
        if aug_idx < len(self.augmentations):
            # Simple tensor-space augmentations
            if aug_idx == 0:  # Horizontal flip
                image_unnorm = torch.flip(image_unnorm, [2])
                mask = torch.flip(mask, [2])
            elif aug_idx == 1:  # Brightness
                factor = random.uniform(0.7, 1.3)
                image_unnorm = torch.clamp(image_unnorm * factor, 0, 1)
            elif aug_idx == 2:  # Contrast
                mean = image_unnorm.mean()
                factor = random.uniform(0.7, 1.3)
                image_unnorm = torch.clamp((image_unnorm - mean) * factor + mean, 0, 1)

        # Re-normalize
        for i in range(3):
            image_unnorm[i] = (image_unnorm[i] - IMAGENET_MEAN[i]) / IMAGENET_STD[i]

        return image_unnorm, mask


def save_processed_data(dataset, output_image_dir, output_mask_dir):
    """Save processed dataset to disk."""
    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_mask_dir.mkdir(parents=True, exist_ok=True)

    for i, (image, mask) in enumerate(dataset):
        # Denormalize image
        img = image.clone()
        for c in range(3):
            img[c] = img[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
        img = torch.clamp(img * 255, 0, 255).byte().permute(1, 2, 0).numpy()

        # Save image
        Image.fromarray(img).save(output_image_dir / f"sample_{i:04d}.png")

        # Save mask
        mask_np = (mask.squeeze().numpy() * 255).astype(np.uint8)
        Image.fromarray(mask_np).save(output_mask_dir / f"sample_{i:04d}.png")

        if (i + 1) % 100 == 0:
            print(f"  Saved {i + 1}/{len(dataset)} samples")

    print(f"Total saved: {len(dataset)} samples")


def visualize_augmentations(dataset, save_path, n_samples=4):
    """Visualize original and augmented samples side by side."""
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))

    if n_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_samples):
        idx = random.randint(0, len(dataset) - 1)
        image, mask = dataset[idx]

        # Denormalize
        img = image.clone()
        for c in range(3):
            img[c] = img[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
        img = torch.clamp(img, 0, 1).permute(1, 2, 0).numpy()

        axes[i, 0].imshow(img)
        axes[i, 0].set_title('Image', fontsize=12)
        axes[i, 0].axis('off')

        axes[i, 1].imshow(mask.squeeze(), cmap='gray')
        axes[i, 1].set_title('Ground Truth Mask', fontsize=12)
        axes[i, 1].axis('off')

        # Overlay
        overlay = img.copy()
        mask_np = mask.squeeze().numpy()
        overlay[mask_np > 0.5] = [1, 0, 0]  # Red overlay on foreground
        overlay = (img * 0.5 + overlay * 0.5)
        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title('Overlay (Red=Person)', fontsize=12)
        axes[i, 2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved to {save_path}")


def visualize_data_distribution(metadata_file, save_path):
    """Visualize dataset split distribution."""
    import csv

    splits = {'train': 0, 'val': 0, 'test': 0}
    image_sizes = []

    with open(metadata_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            splits[row['split']] += 1

    # Plot distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Split distribution
    colors = ['#2196F3', '#FF9800', '#4CAF50']
    axes[0].bar(splits.keys(), splits.values(), color=colors, edgecolor='black', width=0.6)
    axes[0].set_title('Dataset Split Distribution', fontsize=14)
    axes[0].set_ylabel('Number of Samples')
    for i, (k, v) in enumerate(splits.items()):
        axes[0].text(i, v + 5, str(v), ha='center', fontsize=12, fontweight='bold')

    # Image size distribution (if raw images available)
    raw_images_dir = RAW_DIR / "images"
    if raw_images_dir.exists():
        sizes = []
        for f in list(raw_images_dir.iterdir())[:50]:  # Sample first 50
            try:
                img = Image.open(f)
                sizes.append(img.size)
            except:
                pass

        if sizes:
            widths, heights = zip(*sizes)
            axes[1].scatter(widths, heights, alpha=0.6, s=50)
            axes[1].axhline(y=IMAGE_SIZE, color='r', linestyle='--', label=f'Target: {IMAGE_SIZE}')
            axes[1].axvline(x=IMAGE_SIZE, color='r', linestyle='--')
            axes[1].set_title('Original Image Sizes (sample)', fontsize=14)
            axes[1].set_xlabel('Width')
            axes[1].set_ylabel('Height')
            axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Distribution visualization saved to {save_path}")


def main():
    print("=" * 60)
    print("Step 2: Data Preprocessing & Augmentation")
    print("=" * 60)

    metadata_file = DATA_DIR / "metadata.csv"
    raw_images = RAW_DIR / "images"
    raw_masks = RAW_DIR / "masks"

    if not metadata_file.exists():
        print("ERROR: metadata.csv not found. Run 01_data_collection.py first.")
        sys.exit(1)

    # Create base datasets
    print("\n[1/4] Creating base datasets...")
    train_dataset = IDPhotoDataset(raw_images, raw_masks, metadata_file, split='train', augment=False)
    val_dataset = IDPhotoDataset(raw_images, raw_masks, metadata_file, split='val', augment=False)
    test_dataset = IDPhotoDataset(raw_images, raw_masks, metadata_file, split='test', augment=False)

    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val:   {len(val_dataset)} samples")
    print(f"  Test:  {len(test_dataset)} samples")

    # Create augmented dataset
    print("\n[2/4] Creating augmented training dataset...")
    aug_train_dataset = AugmentedIDPhotoDataset(train_dataset, AUGMENTATION_FACTOR)
    print(f"  Augmented train: {len(aug_train_dataset)} samples ({AUGMENTATION_FACTOR}x original)")

    # Save processed data
    print("\n[3/4] Saving processed data...")
    save_processed_data(
        aug_train_dataset,
        PROCESSED_DIR / "train_images",
        PROCESSED_DIR / "train_masks"
    )
    save_processed_data(
        val_dataset,
        PROCESSED_DIR / "val_images",
        PROCESSED_DIR / "val_masks"
    )

    # Visualize
    print("\n[4/4] Generating visualizations...")
    visualize_augmentations(
        aug_train_dataset,
        DATA_DIR / "sample_augmentations.png",
        n_samples=4
    )
    visualize_data_distribution(
        metadata_file,
        DATA_DIR / "data_distribution.png"
    )

    # Summary
    print(f"\n{'='*60}")
    print("Preprocessing Complete!")
    print(f"  Processed data: {PROCESSED_DIR}")
    print(f"  Visualizations: {DATA_DIR / 'sample_augmentations.png'}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
