"""
Step 3: Model Training
=======================
Trains the U-Net model with ResNet34 backbone for background removal.

Training Details:
- Loss: Alpha L1 + weighted alpha-gradient L1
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
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import argparse
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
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
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def parse_args():
    parser = argparse.ArgumentParser(description='Train the alpha-matting model.')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--image-size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--early-stopping-patience', type=int, default=10,
                        help='Set to 0 to disable early stopping.')
    parser.add_argument('--gradient-weight', type=float, default=0.5)
    parser.add_argument('--scheduler', choices=('plateau', 'cosine', 'none'), default='plateau')
    parser.add_argument('--scheduler-patience', type=int, default=5)
    parser.add_argument('--scheduler-factor', type=float, default=0.5)
    parser.add_argument('--run-name', default='', help='Optional short experiment label.')
    parser.add_argument('--data-source', choices=('aim500',), default='aim500',
                        help='Train using AIM-500 only.')
    return parser.parse_args()


def make_run_id(args):
    run_id = (
        f"e{args.epochs}_bs{args.batch_size}_lr{args.learning_rate:g}_"
        f"wd{args.weight_decay:g}_img{args.image_size}_s{args.seed}_"
        f"sch{args.scheduler}_esp{args.early_stopping_patience}_gw{args.gradient_weight:g}_"
        f"src{args.data_source}"
    )
    if args.run_name:
        run_id = f"{run_id}_{args.run_name}"
    return f"{run_id}_{time.strftime('%Y%m%d_%H%M%S')}"


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Random seed set to {seed}")


class AlphaMattingLoss(nn.Module):
    """Combine per-pixel alpha error with edge-gradient consistency."""

    def __init__(self, gradient_weight=0.5):
        super().__init__()
        self.gradient_weight = gradient_weight

    def forward(self, pred, target):
        alpha_loss = F.l1_loss(pred, target)
        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
        gradient_loss = F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)
        total_loss = alpha_loss + self.gradient_weight * gradient_loss
        return total_loss, alpha_loss.item(), gradient_loss.item()

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_alpha = 0.0
    total_gradient = 0.0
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
        loss, alpha_loss, gradient_loss = criterion(outputs, masks)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Compute metrics
        iou, dice_score, _ = compute_metrics(outputs, masks)

        total_loss += loss.item()
        total_alpha += alpha_loss
        total_gradient += gradient_loss
        total_iou += iou
        total_dice_score += dice_score
        n_batches += 1

        if (i + 1) % 10 == 0:
            print(f"  Batch {i+1}/{len(dataloader)} | "
                  f"Loss: {loss.item():.4f} | "
                  f"IoU: {iou:.4f} | Dice: {dice_score:.4f}")

    avg_loss = total_loss / n_batches
    avg_alpha = total_alpha / n_batches
    avg_gradient = total_gradient / n_batches
    avg_iou = total_iou / n_batches
    avg_dice_score = total_dice_score / n_batches

    return {
        'loss': avg_loss,
        'alpha_loss': avg_alpha,
        'gradient_loss': avg_gradient,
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
            loss, alpha_loss, gradient_loss = criterion(outputs, masks)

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


def train(args):
    """Main training function."""
    print("=" * 60)
    print("Step 3: Model Training")
    print("=" * 60)
    print(f"\nDevice: {DEVICE}")
    print(f"Image size: {args.image_size}x{args.image_size}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Scheduler: {args.scheduler}")

    # Set seed
    set_seed(args.seed)

    run_id = make_run_id(args)
    checkpoint_dir = MODEL_DIR / "checkpoints" / run_id
    results_dir = BASE_DIR / "results" / run_id

    # Create directories
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    results_dir.mkdir(parents=True, exist_ok=False)
    (results_dir / "sample_predictions").mkdir(exist_ok=True)
    with open(results_dir / "config.json", "w") as config_file:
        json.dump(vars(args), config_file, indent=2)

    # Create dataloaders
    print("\n[1/5] Loading data...")
    train_loader, val_loader, _ = create_dataloaders(
        raw_images_dir=RAW_DIR / "images",
        raw_masks_dir=RAW_DIR / "masks",
        metadata_file=DATA_DIR / "metadata.csv",
        batch_size=args.batch_size,
        image_size=args.image_size,
        split='all',
    )

    print(f"  Train samples: {len(train_loader.dataset)}")
    print(f"  Validation samples: {len(val_loader.dataset)}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    if len(train_loader.dataset) == 0 or len(val_loader.dataset) == 0:
        raise ValueError('Training and validation datasets must both contain samples.')

    # Create model
    print("\n[2/5] Initializing model...")
    model = UNetResNet34(pretrained=True).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {n_params:,}")
    print(f"  Trainable parameters: {n_trainable:,}")

    # Loss and optimizer
    criterion = AlphaMattingLoss(gradient_weight=args.gradient_weight)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    if args.scheduler == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=args.scheduler_factor,
            patience=args.scheduler_patience
        )
    elif args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = None

    # Training loop
    print("\n[3/5] Starting training...")
    best_val_loss = float("inf")
    patience_counter = 0
    history = {
        'train_loss': [], 'val_loss': [],
        'train_iou': [], 'val_iou': [],
        'train_dice': [], 'val_dice': [],
        'val_accuracy': [],
        'learning_rate': []
    }

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'─'*60}")
        print(f"Epoch {epoch}/{args.epochs} | LR: {optimizer.param_groups[0]['lr']:.2e}")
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
        if args.scheduler == 'plateau':
            scheduler.step(val_metrics['loss'])
        elif args.scheduler == 'cosine':
            scheduler.step()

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
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            patience_counter = 0

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'val_iou': val_metrics['iou'],
                'val_dice': val_metrics['dice_score'],
                'config': {
                    'image_size': args.image_size,
                    'epochs': args.epochs,
                    'learning_rate': args.learning_rate,
                    'batch_size': args.batch_size,
                    'weight_decay': args.weight_decay,
                    'seed': args.seed,
                    'early_stopping_patience': args.early_stopping_patience,
                    'gradient_weight': args.gradient_weight,
                    'scheduler': args.scheduler,
                    'scheduler_patience': args.scheduler_patience,
                    'scheduler_factor': args.scheduler_factor,
                    'run_id': run_id
                }
            }
            torch.save(checkpoint, checkpoint_dir / "best_model.pth")
            print(f"  ★ Saved best model (Val loss: {best_val_loss:.4f})")

            # Save sample predictions
            save_sample_predictions(model, val_loader, DEVICE,
                                    results_dir / "sample_predictions", epoch)
        else:
            patience_counter += 1

        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_metrics['iou'],
                'val_loss': val_metrics['loss'],
                'config': vars(args)
            }, checkpoint_dir / f"checkpoint_epoch_{epoch}.pth")

        # Early stopping
        if args.early_stopping_patience > 0 and patience_counter >= args.early_stopping_patience:
            print(f"\nEarly stopping at epoch {epoch} (patience={args.early_stopping_patience})")
            break

    # Training complete
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"  Total time: {elapsed/60:.1f} minutes")
    print(f"  Best Val loss: {best_val_loss:.4f}")
    print(f"  Run ID: {run_id}")
    print(f"  Best model: {checkpoint_dir / 'best_model.pth'}")

    # [4/5] Plot training curves
    print("\n[4/5] Plotting training curves...")
    plot_training_curves(history, results_dir / "training_curves.png")

    # [5/5] Save training log
    import csv
    log_path = results_dir / "training_log.csv"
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
    train(parse_args())
