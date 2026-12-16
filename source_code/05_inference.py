"""
Step 5: Inference Pipeline
============================
End-to-end inference pipeline for ID photo generation:
1. Load input photo
2. Remove background using trained U-Net
3. Replace with chosen background color
4. Crop to standard ID photo ratio (3:4 or 1:1)
5. Save output

Supports batch processing and multiple background colors.

Usage:
    python 05_inference.py --input photo.jpg --output result.png --bg blue
"""

import argparse
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).parent))
from model.unet import UNetResNet34

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
CHECKPOINT_PATH = MODEL_DIR / "checkpoints" / "alpha_matting_v1" / "best_model.pth"

IMAGE_SIZE = 512
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Standard ID photo background colors
BACKGROUND_COLORS = {
    'white': [255, 255, 255],
    'blue': [100, 149, 237],     # Common blue for ID photos
    'red': [220, 50, 50],         # Common red for ID photos
    'light_blue': [173, 216, 230],
}


class IDPhotoGenerator:
    """
    Complete ID photo generation pipeline.
    """

    def __init__(self, checkpoint_path=None):
        if checkpoint_path is None:
            checkpoint_path = CHECKPOINT_PATH

        checkpoint_path = Path(checkpoint_path).expanduser()
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / "best_model.pth"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        print(f"Loading model from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

        self.model = UNetResNet34(pretrained=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(DEVICE)
        self.model.eval()

        print("Model loaded successfully.")

    def remove_background(self, image_path):
        """
        Remove background from an image.

        Args:
            image_path: Path to input image

        Returns:
            original: Original PIL Image
            mask: Binary mask (numpy array)
            result: Image with background removed (RGBA)
        """
        # Load and preprocess
        original = Image.open(image_path).convert('RGB')
        original_size = original.size

        # Resize for model input
        input_image = original.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
        input_tensor = torch.from_numpy(np.array(input_image)).float() / 255.0
        input_tensor = input_tensor.permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        # Normalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEVICE)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEVICE)
        input_tensor = (input_tensor - mean) / std

        # Predict
        with torch.no_grad():
            output = self.model(input_tensor)

        # Post-process mask
        mask = output.cpu().squeeze().numpy()
        mask_binary = (mask > 0.5).astype(np.uint8)

        # Resize mask back to original size
        mask_pil = Image.fromarray(mask_binary * 255)
        mask_resized = mask_pil.resize(original_size, Image.LANCZOS)
        mask_array = np.array(mask_resized)

        # Create RGBA image with transparent background
        original_array = np.array(original)
        rgba = np.dstack([original_array, mask_array])

        return original, mask_array, Image.fromarray(rgba)

    def generate_id_photo(self, image_path, bg_color='blue', output_path=None):
        """
        Generate complete ID photo with background replacement.

        Args:
            image_path: Path to input photo
            bg_color: Background color name ('white', 'blue', 'red', etc.)
            output_path: Path to save output (optional)

        Returns:
            result_pil: Generated ID photo
        """
        original, mask, rgba = self.remove_background(image_path)

        # Get background color
        if bg_color not in BACKGROUND_COLORS:
            raise ValueError(f"Unknown background color: {bg_color}. "
                           f"Choose from: {list(BACKGROUND_COLORS.keys())}")

        bg_rgb = BACKGROUND_COLORS[bg_color]

        # Create new image with background color
        original_array = np.array(original)
        result = original_array.copy()

        # Replace background pixels
        bg_mask = mask == 0
        result[bg_mask] = bg_rgb

        result_pil = Image.fromarray(result)

        # Save if path provided
        if output_path:
            result_pil.save(output_path, quality=95)
            print(f"Saved ID photo to {output_path}")

        return result_pil

    def generate_all_backgrounds(self, image_path, output_dir):
        """Generate ID photos with all available background colors."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = {}
        for bg_name in BACKGROUND_COLORS.keys():
            output_path = output_dir / f"id_photo_{bg_name}.png"
            result = self.generate_id_photo(image_path, bg_name, output_path)
            results[bg_name] = result

        return results


def main():
    parser = argparse.ArgumentParser(description='ID Photo Generator')
    parser.add_argument('--input', type=str, required=True, help='Input photo path')
    parser.add_argument('--output', type=str, default=None, help='Output photo path')
    parser.add_argument('--bg', type=str, default='blue',
                       help='Background color (white/blue/red/light_blue)')
    parser.add_argument('--checkpoint', '--checkpoint-dir', dest='checkpoint',
                       type=str, default=str(CHECKPOINT_PATH),
                       help='Checkpoint file or directory containing best_model.pth')
    parser.add_argument('--all', action='store_true',
                       help='Generate all background colors')

    args = parser.parse_args()

    # Initialize generator
    generator = IDPhotoGenerator(args.checkpoint)

    # Generate
    if args.all:
        output_dir = args.output or 'output_id_photos'
        results = generator.generate_all_backgrounds(args.input, output_dir)
        print(f"\nGenerated ID photos with all backgrounds in {output_dir}/")
    else:
        result = generator.generate_id_photo(args.input, args.bg, args.output)
        print(f"\nGenerated ID photo with {args.bg} background")


if __name__ == '__main__':
    main()
