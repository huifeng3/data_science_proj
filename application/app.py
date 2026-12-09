"""
AI ID Photo Generator - FastAPI Application
=============================================
Production-ready web application for AI-powered ID photo generation.

Features:
- Upload a photo and automatically remove background
- Choose background color (white/blue/red)
- Real-time preview and download
- RESTful API for integration

API Endpoints:
- GET  /              : Frontend UI
- POST /api/upload     : Upload photo and get processed result
- GET  /api/health     : Health check

Usage:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import io
import base64
import numpy as np
from pathlib import Path
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import uvicorn

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
MODEL_CHECKPOINT = Path(__file__).parent.parent / "source_code" / "model" / "checkpoints" / "best_model.pth"
STATIC_DIR = BASE_DIR / "static"
IMAGE_SIZE = 512
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Background color options
BACKGROUND_COLORS = {
    'white': [255, 255, 255],
    'blue': [100, 149, 237],
    'red': [220, 50, 50],
    'light_blue': [173, 216, 230],
}

# ──────────────────────────────────────────────
# Model Loading
# ──────────────────────────────────────────────
model = None

def load_model():
    """Load the trained U-Net model."""
    global model

    if not MODEL_CHECKPOINT.exists():
        print(f"WARNING: Model checkpoint not found at {MODEL_CHECKPOINT}")
        print("Using placeholder mode - background removal will use rembg fallback.")
        model = None
        return

    print(f"Loading model from {MODEL_CHECKPOINT}...")

    # Import model architecture
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "source_code"))
    from model.unet import UNetResNet34

    checkpoint = torch.load(MODEL_CHECKPOINT, map_location=DEVICE)
    model = UNetResNet34(pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()

    print(f"Model loaded successfully on {DEVICE}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    load_model()
    yield
    print("Shutting down...")

# ──────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────
app = FastAPI(
    title="AI ID Photo Generator",
    description="Remove background and generate ID photos with different colors",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ──────────────────────────────────────────────
# Image Processing Functions
# ──────────────────────────────────────────────
def process_image(image_bytes, bg_color='blue'):
    """
    Process uploaded image: remove background and replace with chosen color.

    Args:
        image_bytes: Raw image bytes
        bg_color: Background color name

    Returns:
        processed_bytes: Processed image bytes
        mask_base64: Base64 encoded mask for visualization
    """
    # Load image
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    original_size = image.size

    # Resize for model
    input_image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    input_array = np.array(input_image).astype(np.float32) / 255.0

    # Normalize
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    input_array = (input_array - mean) / std

    input_tensor = torch.from_numpy(input_array).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    # Predict mask
    if model is not None:
        with torch.no_grad():
            output = model(input_tensor)
        mask = output.cpu().squeeze().numpy()
    else:
        # Fallback: use simple thresholding (for demo without trained model)
        from rembg import remove
        result = remove(image)
        mask = np.array(result)[:, :, 3] / 255.0

    # Binarize and resize mask
    mask_binary = (mask > 0.5).astype(np.uint8)
    mask_pil = Image.fromarray(mask_binary * 255)
    mask_resized = mask_pil.resize(original_size, Image.LANCZOS)
    mask_array = np.array(mask_resized)

    # Create result with background color
    bg_rgb = BACKGROUND_COLORS.get(bg_color, BACKGROUND_COLORS['blue'])
    original_array = np.array(image)
    result = original_array.copy()
    result[mask_array == 0] = bg_rgb

    # Save result
    result_pil = Image.fromarray(result)
    buffer = io.BytesIO()
    result_pil.save(buffer, format='PNG', quality=95)
    processed_bytes = buffer.getvalue()

    # Create mask visualization
    mask_vis = np.stack([mask_array] * 3, axis=-1)
    mask_pil_vis = Image.fromarray(mask_vis)
    mask_buffer = io.BytesIO()
    mask_pil_vis.save(mask_buffer, format='PNG')
    mask_base64 = base64.b64encode(mask_buffer.getvalue()).decode('utf-8')

    return processed_bytes, mask_base64


# ──────────────────────────────────────────────
# API Endpoints
# ──────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the frontend HTML page."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text())
    return HTMLResponse(content="<h1>Frontend not found</h1>")


@app.post("/api/upload")
async def upload_photo(
    file: UploadFile = File(...),
    bg_color: str = Form("blue")
):
    """
    Upload a photo and generate ID photo with chosen background.

    Args:
        file: Uploaded image file (JPG/PNG)
        bg_color: Background color (white/blue/red/light_blue)

    Returns:
        JSON with processed image (base64) and mask visualization
    """
    # Validate file type
    if file.content_type not in ['image/jpeg', 'image/png', 'image/jpg']:
        raise HTTPException(status_code=400, detail="Only JPG and PNG images are supported")

    # Read file
    image_bytes = await file.read()

    if len(image_bytes) > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=400, detail="File too large (max 10MB)")

    # Validate background color
    if bg_color not in BACKGROUND_COLORS:
        raise HTTPException(status_code=400,
                          detail=f"Invalid background color. Choose from: {list(BACKGROUND_COLORS.keys())}")

    try:
        # Process image
        processed_bytes, mask_base64 = process_image(image_bytes, bg_color)

        # Encode result
        result_base64 = base64.b64encode(processed_bytes).decode('utf-8')

        return JSONResponse(content={
            "success": True,
            "image": result_base64,
            "mask": mask_base64,
            "bg_color": bg_color,
            "message": "ID photo generated successfully!"
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "background_colors": list(BACKGROUND_COLORS.keys())
    }


@app.get("/api/colors")
async def get_colors():
    """Get available background colors."""
    return {
        "colors": [
            {"name": name, "rgb": rgb, "hex": f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"}
            for name, rgb in BACKGROUND_COLORS.items()
        ]
    }


# ──────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("AI ID Photo Generator - Starting Server")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_CHECKPOINT}")
    print(f"Open http://localhost:8000 in your browser")
    print("=" * 60)

    uvicorn.run(app, host="0.0.0.0", port=8000)
