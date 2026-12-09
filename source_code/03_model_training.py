"""
Step 3: Model Training
=======================
Trains the U-Net model with ResNet34 backbone for background removal.

Training Details:
- Loss: Combined BCE + Dice Loss
- Optimizer: Adam with weight decay
- Scheduler: ReduceLROnPlateau
- Metrics: IoU, Dice Coefficient, Pixel Accuracy
- Logging: TensorBoard-style plots saved as PNG

Outputs:
    model/checkpoints/          # Saved model checkpoints
    results/
    ├── training_curves.png     # Loss & metric curves
    ├── training_log.csv        # Per-epoch metrics
    └── sample_predictions/     # Sample predictions during training
"""

import os
import sys
import time
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))
from model.unet import UNetResNet34
from utils.visualization import (
    plot_training_curves,
    save_sample_predictions,
    compute_metrics
)
from utils.dataset import IDPhotoDataset, create_dataloaders

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
MODEL_DIR = BASE_DIR / "model"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
RESULTS_DIR = BASE_DIR / "results"

# Hyperparameters
EPOCHS = 50
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
IMAGE_SIZE = 512
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42
EARLY_STOPPING_PATIENCE = 10

# Loss weights
BCE_WEIGHT = 1.0
DICE_WEIGHT = 1.0


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Random seed set to {seed}")


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation.
    Better than BCE for imbalanced foreground/background.
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)

        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)

        return 1.0 - dice


class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice Loss.
    BCE provides good gradients, Dice handles class imbalance.
    """

    def __init__(self, bce_weight=1.0, dice_weight=1.0):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        return (
            self.bce_weight * bce_loss +
            self.dice_weight * dice_loss,
            bce_loss.item(),
            dice_loss.item()
        )


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_bce = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_dice_score = 0.0
    n_batches = 0

    pbar = range(len(dataloader))

    for i, (images, masks) in enumerate(dataloader):
        images = images.to(device)
        masks = masks.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)

        # Compute loss
        loss, bce_loss, dice_loss = criterion(outputs, masks)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Compute metrics
        iou, dice_score, _ = compute_metrics(outputs, masks)

        total_loss += loss.item()
        total_bce += bce_loss
        total_dice += dice_loss
        total_iou += iou
        total_dice_score += dice_score
        n_batches += 1

        if (i + 1) % 10 == 0:
            print(f"  Batch {i+1}/{len(dataloader)} | "
                  f"Loss: {loss.item():.4f} | "
                  f"IoU: {iou:.4f} | Dice: {dice_score:.4f}")

    avg_loss = total_loss / n_batches
    avg_bce = total_bce / n_batches
    avg_dice = total_dice / n_batches
    avg_iou = total_iou / n_batches
    avg_dice_score = total_dice_score / n_batches

    return {
        'loss': avg_loss,
        'bce_loss': avg_bce,
        'dice_loss': avg_dice,
        'iou': avg_iou,
        'dice_score': avg_dice_score
    }


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_dice_score = 0.0
    total_accuracy = 0.0
    n_batches = 0

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss, bce_loss, dice_loss = criterion(outputs, masks)

            iou, dice_score, accuracy = compute_metrics(outputs, masks)

            total_loss += loss.item()
            total_iou += iou
            total_dice_score += dice_score
            total_accuracy += accuracy
            n_batches += 1

    return {
        'loss': total_loss / n_batches,
        'iou': total_iou / n_batches,
        'dice_score': total_dice_score / n_batches,
        'accuracy': total_accuracy / n_batches
    }


def train():
    """Main training function."""
    print("=" * 60)
    print("Step 3: Model Training")
    print("=" * 60)
    print(f"\nDevice: {DEVICE}")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    # Set seed
    set_seed(SEED)

    # Create directories
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "sample_predictions").mkdir(exist_ok=True)

    # Create dataloaders
    print("\n[1/5] Loading data...")
    train_loader, val_loader = create_dataloaders(
        raw_images_dir=RAW_DIR / "images",
        raw_masks_dir=RAW_DIR / "masks",
        metadata_file=DATA_DIR / "metadata.csv",
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        split='all'
    )

    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")

    # Create model
    print("\n[2/5] Initializing model...")
    model = UNetResNet34(pretrained=True).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {n_params:,}")
    print(f"  Trainable parameters: {n_trainable:,}")

    # Loss and optimizer
    criterion = CombinedLoss(bce_weight=BCE_WEIGHT, dice_weight=DICE_WEIGHT)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )

    # Training loop
    print("\n[3/5] Starting training...")
    best_val_iou = 0.0
    patience_counter = 0
    history = {
        'train_loss': [], 'val_loss': [],
        'train_iou': [], 'val_iou': [],
        'train_dice': [], 'val_dice': [],
        'val_accuracy': [],
        'learning_rate': []
    }

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        print(f"\n{'─'*60}")
        print(f"Epoch {epoch}/{EPOCHS} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        print(f"{'─'*60}")

        # Train
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE, epoch)
        print(f"  Train — Loss: {train_metrics['loss']:.4f} | "
              f"IoU: {train_metrics['iou']:.4f} | Dice: {train_metrics['dice_score']:.4f}")

        # Validate
        val_metrics = validate(model, val_loader, criterion, DEVICE)
        print(f"  Val   — Loss: {val_metrics['loss']:.4f} | "
              f"IoU: {val_metrics['iou']:.4f} | Dice: {val_metrics['dice_score']:.4f} | "
              f"Acc: {val_metrics['accuracy']:.4f}")

        # Update scheduler
        scheduler.step(val_metrics['loss'])

        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['train_iou'].append(train_metrics['iou'])
        history['val_iou'].append(val_metrics['iou'])
        history['train_dice'].append(train_metrics['dice_score'])
        history['val_dice'].append(val_metrics['dice_score'])
        history['val_accuracy'].append(val_metrics['accuracy'])
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])

        # Save best model
        if val_metrics['iou'] > best_val_iou:
            best_val_iou = val_metrics['iou']
            patience_counter = 0

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_metrics['iou'],
                'val_dice': val_metrics['dice_score'],
                'config': {
                    'image_size': IMAGE_SIZE,
                    'epochs': EPOCHS,
                    'learning_rate': LEARNING_RATE,
                    'batch_size': BATCH_SIZE
                }
            }
            torch.save(checkpoint, CHECKPOINT_DIR / "best_model.pth")
            print(f"  ★ Saved best model (Val IoU: {best_val_iou:.4f})")

            # Save sample predictions
            save_sample_predictions(model, val_loader, DEVICE,
                                    RESULTS_DIR / "sample_predictions", epoch)
        else:
            patience_counter += 1

        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_metrics['iou']
            }, CHECKPOINT_DIR / f"checkpoint_epoch_{epoch}.pth")

        # Early stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch} (patience={EARLY_STOPPING_PATIENCE})")
            break

    # Training complete
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"  Total time: {elapsed/60:.1f} minutes")
    print(f"  Best Val IoU: {best_val_iou:.4f}")
    print(f"  Best model: {CHECKPOINT_DIR / 'best_model.pth'}")

    # [4/5] Plot training curves
    print("\n[4/5] Plotting training curves...")
    plot_training_curves(history, RESULTS_DIR / "training_curves.png")

    # [5/5] Save training log
    import csv
    log_path = RESULTS_DIR / "training_log.csv"
    n_epochs = len(history['train_loss'])
    with open(log_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'epoch', 'train_loss', 'val_loss', 'train_iou', 'val_iou',
            'train_dice', 'val_dice', 'val_accuracy', 'learning_rate'
        ])
        writer.writeheader()
        for i in range(n_epochs):
            writer.writerow({
                'epoch': i + 1,
                'train_loss': f"{history['train_loss'][i]:.6f}",
                'val_loss': f"{history['val_loss'][i]:.6f}",
                'train_iou': f"{history['train_iou'][i]:.6f}",
                'val_iou': f"{history['val_iou'][i]:.6f}",
                'train_dice': f"{history['train_dice'][i]:.6f}",
                'val_dice': f"{history['val_dice'][i]:.6f}",
                'val_accuracy': f"{history['val_accuracy'][i]:.6f}",
                'learning_rate': f"{history['learning_rate'][i]:.2e}"
            })
    print(f"  Training log saved to {log_path}")

    print(f"\n{'='*60}")


if __name__ == '__main__':
    train()
