"""
Step 4: Model Evaluation
=========================
Evaluates the trained model on the test set and generates
comprehensive visualizations for the project report.

Outputs:
    results/
    ├── evaluation_metrics.png    # Bar charts of metrics
    ├── confusion_matrix.png      # Confusion matrix visualization
    ├── test_predictions.png      # Sample test set predictions
    ├── roc_curve.png             # ROC curve analysis
    └── qualitative_results/      # High-quality before/after examples
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
from sklearn.metrics import roc_curve, auc, confusion_matrix

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from model.unet import UNetResNet34
from utils.dataset import IDPhotoDataset, create_dataloaders
from utils.visualization import compute_metrics

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
MODEL_DIR = BASE_DIR / "model"
RESULTS_DIR = BASE_DIR / "results" / "alpha_matting_v1"
IMAGE_SIZE = 512
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 8


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate a trained segmentation checkpoint.')
    parser.add_argument(
        '--checkpoint-dir',
        type=Path,
        default=MODEL_DIR / 'checkpoints' / 'alpha_matting_v1',
        help='Directory containing best_model.pth. Relative paths are resolved from source_code.'
    )
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument(
        '--results-dir',
        type=Path,
        default=None,
        help='Optional output directory. By default, a unique directory is created under results/evaluations.'
    )
    return parser.parse_args()


def load_trained_model(checkpoint_path):
    """Load the best trained model."""
    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    model = UNetResNet34(pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()

    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Val IoU: {checkpoint['val_iou']:.4f}")
    print(f"  Val Dice: {checkpoint['val_dice']:.4f}")

    return model, checkpoint


def evaluate_on_testset(model, test_loader):
    """Evaluate model on test set."""
    print("\n[1/5] Evaluating on test set...")

    all_preds = []
    all_targets = []
    all_probs = []

    total_iou = 0.0
    total_dice = 0.0
    total_accuracy = 0.0
    n_batches = 0
    total_alpha_mae = 0.0
    total_pixels = 0

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)

            iou, dice, accuracy = compute_metrics(outputs, masks)

            total_iou += iou
            total_dice += dice
            total_accuracy += accuracy
            n_batches += 1

            # Store for ROC analysis
            all_probs.extend(outputs.cpu().view(-1).numpy())
            binary_masks = (masks > 0.5).float()
            all_targets.extend(binary_masks.cpu().view(-1).numpy())
            total_alpha_mae += torch.abs(outputs - masks).sum().item()
            total_pixels += masks.numel()

            # Store binary predictions
            preds = (outputs > 0.5).float()
            all_preds.extend(preds.cpu().view(-1).numpy())

    avg_iou = total_iou / n_batches
    avg_dice = total_dice / n_batches
    avg_accuracy = total_accuracy / n_batches

    print("\n  Test Results:")
    print(f"  IoU:       {avg_iou:.4f}")
    print(f"  Dice:      {avg_dice:.4f}")
    print(f"  Accuracy:  {avg_accuracy:.4f}")
    print(f"  Alpha MAE: {total_alpha_mae / max(total_pixels, 1):.6f}")
    return {
        'iou': avg_iou,
        'dice': avg_dice,
        'accuracy': avg_accuracy,
        'alpha_mae': total_alpha_mae / max(total_pixels, 1),
        'all_probs': np.array(all_probs),
        'all_targets': np.array(all_targets),
        'all_preds': np.array(all_preds)
    }


def plot_evaluation_metrics(metrics, save_path):
    """Plot bar chart of evaluation metrics."""
    print("\n[2/5] Plotting evaluation metrics...")

    fig, ax = plt.subplots(figsize=(10, 6))

    metric_names = ['IoU', 'Dice Score', 'Accuracy']
    values = [metrics['iou'], metrics['dice'], metrics['accuracy']]
    colors = ['#2196F3', '#FF9800', '#4CAF50']

    bars = ax.bar(metric_names, values, color=colors, edgecolor='black', width=0.6)
    ax.set_ylim(0, 1.2)
    ax.set_title('Model Evaluation Metrics (Test Set)', fontsize=16, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12)

    # Add value labels
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{value:.4f}', ha='center', va='bottom', fontsize=14, fontweight='bold')

    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved to {save_path}")


def plot_roc_curve(metrics, save_path):
    """Plot ROC curve."""
    print("\n[3/5] Plotting ROC curve...")

    fpr, tpr, thresholds = roc_curve(metrics['all_targets'], metrics['all_probs'])
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=14)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved to {save_path}")


def plot_confusion_matrix(metrics, save_path):
    """Plot confusion matrix."""
    print("\n[4/5] Plotting confusion matrix...")

    # Sample a subset for visualization
    n_samples = min(10000, len(metrics['all_targets']))
    indices = np.random.choice(len(metrics['all_targets']), n_samples, replace=False)

    y_true = metrics['all_targets'][indices]
    y_pred = metrics['all_preds'][indices]

    cm = confusion_matrix(y_true.astype(int), y_pred.astype(int))

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.set_title('Confusion Matrix (Pixel-level)', fontsize=14)

    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f'{cm[i, j]:,}',
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black',
                    fontsize=14, fontweight='bold')

    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Background', 'Person'])
    ax.set_yticklabels(['Background', 'Person'])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved to {save_path}")


def plot_test_predictions(model, test_loader, save_path, n_samples=6):
    """Plot sample test predictions."""
    print("\n[5/5] Plotting test predictions...")

    model.eval()
    images, masks = next(iter(test_loader))

    with torch.no_grad():
        images_dev = images.to(DEVICE)
        outputs = model(images_dev)

    fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4 * n_samples))

    for i in range(min(n_samples, len(images))):
        # Denormalize image
        img = images[i].clone()
        for c in range(3):
            img[c] = img[c] * 0.225 + 0.485
        img = torch.clamp(img, 0, 1).permute(1, 2, 0).numpy()

        # Ground truth
        gt = masks[i].squeeze().numpy()

        # Prediction
        pred = outputs[i].cpu().squeeze().numpy()

        # Background removal result
        removed_bg = img.copy()
        removed_bg[pred < 0.5] = [1, 1, 1]  # White background

        axes[i, 0].imshow(img)
        axes[i, 0].set_title('Original Photo')
        axes[i, 0].axis('off')

        axes[i, 1].imshow(gt, cmap='gray')
        axes[i, 1].set_title('Ground Truth Mask')
        axes[i, 1].axis('off')

        axes[i, 2].imshow(pred, cmap='hot')
        axes[i, 2].set_title('Predicted Mask')
        axes[i, 2].axis('off')

        axes[i, 3].imshow(removed_bg)
        axes[i, 3].set_title('Background Removed')
        axes[i, 3].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved to {save_path}")


def save_qualitative_results(model, test_loader, output_dir):
    """Save high-quality qualitative results for report."""
    print("\n[Bonus] Saving qualitative results...")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    images, masks = next(iter(test_loader))

    with torch.no_grad():
        images_dev = images.to(DEVICE)
        outputs = model(images_dev)

    for i in range(min(4, len(images))):
        # Denormalize
        img = images[i].clone()
        for c in range(3):
            img[c] = img[c] * 0.225 + 0.485
        img = torch.clamp(img * 255, 0, 255).byte().permute(1, 2, 0).numpy()

        pred = outputs[i].cpu().squeeze().numpy()

        # Create result with different background colors
        backgrounds = {
            'white': [255, 255, 255],
            'blue': [100, 149, 237],    # Common ID photo blue
            'red': [220, 50, 50],        # Common ID photo red
        }

        for bg_name, bg_color in backgrounds.items():
            result = img.copy().astype(float)
            mask = pred > 0.5

            # Replace background
            result[~mask] = bg_color

            result = np.clip(result, 0, 255).astype(np.uint8)
            Image.fromarray(result).save(output_dir / f"sample_{i}_bg_{bg_name}.png")

    print(f"  Saved to {output_dir}")


def main(args):
    print("=" * 60)
    print("Step 4: Model Evaluation")
    print("=" * 60)
    print(f"\nDevice: {DEVICE}")

    checkpoint_dir = args.checkpoint_dir
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = BASE_DIR / checkpoint_dir
    checkpoint_dir = checkpoint_dir.resolve()
    checkpoint_path = checkpoint_dir / 'best_model.pth'
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

    results_dir = args.results_dir
    if results_dir is None:
        run_id = f"{checkpoint_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}"
        results_dir = BASE_DIR / 'results' / 'evaluations' / run_id
    elif not results_dir.is_absolute():
        results_dir = BASE_DIR / results_dir
    results_dir.mkdir(parents=True, exist_ok=False)
    (results_dir / "qualitative_results").mkdir(exist_ok=True)

    # Load model
    model, checkpoint = load_trained_model(checkpoint_path)
    image_size = checkpoint.get('config', {}).get('image_size', IMAGE_SIZE)

    # Create test dataloader
    test_loader = create_dataloaders(
        raw_images_dir=RAW_DIR / "images",
        raw_masks_dir=RAW_DIR / "masks",
        metadata_file=DATA_DIR / "metadata.csv",
        batch_size=args.batch_size,
        image_size=image_size,
        split='test'
    )

    # Evaluate
    metrics = evaluate_on_testset(model, test_loader)

    # Visualize
    plot_evaluation_metrics(metrics, results_dir / "evaluation_metrics.png")
    plot_roc_curve(metrics, results_dir / "roc_curve.png")
    plot_confusion_matrix(metrics, results_dir / "confusion_matrix.png")
    plot_test_predictions(model, test_loader, results_dir / "test_predictions.png")
    save_qualitative_results(model, test_loader, results_dir / "qualitative_results")

    print(f"\n{'='*60}")
    print("Evaluation Complete!")
    print(f"  All results saved to: {results_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main(parse_args())
