"""
Visualization utilities for training and evaluation.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import torch
import torch.nn.functional as F

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150


def compute_metrics(pred, target, threshold=0.5):
    """
    Compute segmentation metrics.

    Args:
        pred: Predicted masks (B, 1, H, W), values in [0, 1]
        target: Ground truth masks (B, 1, H, W), binary
        threshold: Threshold for binarization

    Returns:
        iou: Mean IoU score
        dice: Mean Dice coefficient
        accuracy: Mean pixel accuracy
    """
    pred_binary = (pred > threshold).float()
    target = (target > threshold).float()

    # Flatten
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)

    # IoU
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)

    # Dice
    dice = (2.0 * intersection + 1e-6) / (pred_flat.sum() + target_flat.sum() + 1e-6)

    # Accuracy
    accuracy = (pred_flat == target_flat).float().mean()

    return iou.item(), dice.item(), accuracy.item()


def plot_training_curves(history, save_path):
    """
    Plot training and validation curves.

    Args:
        history: Dict with keys 'train_loss', 'val_loss', 'train_iou', etc.
        save_path: Path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss curves
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2)
    axes[0, 0].set_title('Loss Curves', fontsize=14)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # IoU curves
    axes[0, 1].plot(epochs, history['train_iou'], 'b-', label='Train', linewidth=2)
    axes[0, 1].plot(epochs, history['val_iou'], 'r-', label='Validation', linewidth=2)
    axes[0, 1].set_title('IoU Curves', fontsize=14)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('IoU')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Dice curves
    axes[1, 0].plot(epochs, history['train_dice'], 'b-', label='Train', linewidth=2)
    axes[1, 0].plot(epochs, history['val_dice'], 'r-', label='Validation', linewidth=2)
    axes[1, 0].set_title('Dice Coefficient Curves', fontsize=14)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Dice Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Learning rate
    axes[1, 1].plot(epochs, history['learning_rate'], 'g-', linewidth=2)
    axes[1, 1].set_title('Learning Rate Schedule', fontsize=14)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {save_path}")


def save_sample_predictions(model, dataloader, device, output_dir, epoch, n_samples=4):
    """
    Save sample predictions during training.

    Args:
        model: Trained model
        dataloader: Validation dataloader
        device: torch device
        output_dir: Directory to save images
        epoch: Current epoch number
        n_samples: Number of samples to save
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    with torch.no_grad():
        images, masks = next(iter(dataloader))
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4 * n_samples))

        for i in range(min(n_samples, len(images))):
            # Original image (denormalize)
            img = images[i].cpu().clone()
            for c in range(3):
                img[c] = img[c] * 0.225 + 0.485  # Approximate denormalization
            img = torch.clamp(img, 0, 1).permute(1, 2, 0).numpy()

            # Ground truth mask
            gt = masks[i].cpu().squeeze().numpy()

            # Prediction
            pred = outputs[i].cpu().squeeze().numpy()

            # Overlay
            overlay = img.copy()
            overlay[pred > 0.5] = [1, 0, 0]
            overlay = img * 0.5 + overlay * 0.5

            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f'Original')
            axes[i, 0].axis('off')

            axes[i, 1].imshow(gt, cmap='gray')
            axes[i, 1].set_title(f'Ground Truth')
            axes[i, 1].axis('off')

            axes[i, 2].imshow(pred, cmap='hot')
            axes[i, 2].set_title(f'Prediction')
            axes[i, 2].axis('off')

            axes[i, 3].imshow(overlay)
            axes[i, 3].set_title(f'Overlay')
            axes[i, 3].axis('off')

        plt.tight_layout()
        plt.savefig(output_dir / f"epoch_{epoch:03d}.png", dpi=100)
        plt.close()


def visualize_model_architecture(model, save_path):
    """
    Visualize model architecture as a summary table.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('off')

    # Collect layer info
    layer_info = []
    total_params = 0
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Leaf module
            n_params = sum(p.numel() for p in module.parameters())
            total_params += n_params
            if n_params > 0:
                layer_info.append({
                    'name': name,
                    'type': type(module).__name__,
                    'params': n_params
                })

    # Display summary
    summary_text = f"Model Architecture Summary\n\n"
    summary_text += f"Total Parameters: {total_params:,}\n"
    summary_text += f"Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n\n"
    summary_text += "Layer Breakdown:\n"
    summary_text += "─" * 60 + "\n"

    for info in layer_info[:20]:  # Show first 20 layers
        summary_text += f"{info['name']:30s} | {info['type']:20s} | {info['params']:>10,} params\n"

    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Model architecture saved to {save_path}")
