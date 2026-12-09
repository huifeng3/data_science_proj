"""
Dataset utilities for loading and preparing data.
"""

import csv
import random
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class IDPhotoDataset(Dataset):
    """
    PyTorch Dataset for ID photo background removal.
    """

    def __init__(self, image_dir, mask_dir, metadata_file, split='train',
                 image_size=512, augment=False):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size

        # Load metadata
        self.samples = []
        with open(metadata_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['split'] == split:
                    self.samples.append(row)

        # Transforms
        train_transforms = [
            transforms.Resize((image_size, image_size)),
        ]
        if augment:
            train_transforms.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ])
        train_transforms.extend([
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        self.image_transform = transforms.Compose(train_transforms)
        self.mask_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image
        img_path = self.image_dir / sample['image_path']
        image = Image.open(img_path).convert('RGB')

        # Load mask
        mask_path = self.mask_dir / sample['mask_path']
        mask = Image.open(mask_path).convert('L')

        # Apply transforms
        image = self.image_transform(image)
        mask = self.mask_transform(mask)

        # Binarize mask
        mask = (mask > 0.5).float()

        return image, mask


def create_dataloaders(raw_images_dir, raw_masks_dir, metadata_file,
                       batch_size=8, image_size=512, num_workers=2, split='train'):
    """Create dataloaders for specified split(s)."""

    if split == 'all':
        train_dataset = IDPhotoDataset(
            raw_images_dir, raw_masks_dir, metadata_file,
            split='train', image_size=image_size, augment=True
        )
        val_dataset = IDPhotoDataset(
            raw_images_dir, raw_masks_dir, metadata_file,
            split='val', image_size=image_size, augment=False
        )
        test_dataset = IDPhotoDataset(
            raw_images_dir, raw_masks_dir, metadata_file,
            split='test', image_size=image_size, augment=False
        )

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True
        )
        return train_loader, val_loader, test_loader
    else:
        dataset = IDPhotoDataset(
            raw_images_dir, raw_masks_dir, metadata_file,
            split=split, image_size=image_size, augment=(split == 'train')
        )
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=(split == 'train'),
            num_workers=num_workers, pin_memory=True
        )
        return loader
