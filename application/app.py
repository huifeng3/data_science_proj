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
from PIL import Image, ImageOps, UnidentifiedImageError
import uvicorn

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DEFAULT_MODEL_CHECKPOINT = BASE_DIR.parent / "source_code" / "model" / "checkpoints" / "best_model.pth"
MODEL_CHECKPOINT = Path(os.environ.get("MODEL_CHECKPOINT", str(DEFAULT_MODEL_CHECKPOINT))).expanduser()
STATIC_DIR = BASE_DIR / "static"
IMAGE_SIZE = 512
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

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

    checkpoint_path = MODEL_CHECKPOINT
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "best_model.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found at {checkpoint_path}. "
            "Set MODEL_CHECKPOINT to a checkpoint file or its directory."
        )

    print(f"Loading model from {checkpoint_path}...")

    # Import model architecture
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "source_code"))
    from model.unet import UNetResNet34

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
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
def process_image(image_bytes, bg_color='blue', background_bytes=None):
    """
    Process uploaded image: remove background and replace with chosen color.

    Args:
        image_bytes: Raw image bytes
        bg_color: Background color name, used when no background image is supplied
        background_bytes: Optional uploaded background image

    Returns:
        processed_bytes: Processed image bytes
        mask_base64: Base64 encoded mask for visualization
    """
    # Load image
    with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
        image = ImageOps.exif_transpose(uploaded_image).convert('RGB')
    original_size = image.size

    # Resize for model
    input_image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    input_array = np.array(input_image).astype(np.float32) / 255.0

    # Normalize
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    input_array = (input_array - mean) / std

    input_tensor = torch.from_numpy(input_array).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    if model is None:
        raise RuntimeError("The trained model is not loaded.")

    with torch.inference_mode():
        output = model(input_tensor)
    alpha = output.detach().float().cpu().squeeze().numpy()
    if alpha.ndim != 2:
        raise ValueError(f"Expected a single-channel alpha matte, got shape {alpha.shape}")
    alpha = np.clip(alpha, 0.0, 1.0)
    alpha_image = Image.fromarray(np.round(alpha * 255).astype(np.uint8))
    alpha_image = alpha_image.resize(original_size, Image.Resampling.LANCZOS)
    alpha = np.asarray(alpha_image, dtype=np.float32) / 255.0

    if background_bytes:
        with Image.open(io.BytesIO(background_bytes)) as uploaded_background:
            background = ImageOps.exif_transpose(uploaded_background).convert('RGB')
        background = ImageOps.fit(
            background,
            original_size,
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
        background_array = np.asarray(background, dtype=np.float32)
    else:
        background_array = np.asarray(BACKGROUND_COLORS[bg_color], dtype=np.float32)
    original_array = np.asarray(image, dtype=np.float32)
    result = np.rint(
        original_array * alpha[..., None] + background_array * (1.0 - alpha[..., None])
    ).clip(0, 255).astype(np.uint8)

    # Save result
    result_pil = Image.fromarray(result)
    buffer = io.BytesIO()
    result_pil.save(buffer, format='PNG')
    processed_bytes = buffer.getvalue()

    # Create mask visualization
    mask_array = np.round(alpha * 255).astype(np.uint8)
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
    bg_color: str = Form("blue"),
    bg_image: UploadFile | None = File(default=None),
):
    """
    Upload a photo and generate ID photo with chosen background.

    Args:
        file: Uploaded image file (JPG/PNG)
        bg_color: Background color (white/blue/red/light_blue), unless bg_image is supplied
        bg_image: Optional background image (JPG/PNG)

    Returns:
        JSON with processed image (base64) and mask visualization
    """
    # Validate file type
    if file.content_type not in ['image/jpeg', 'image/png', 'image/jpg']:
        raise HTTPException(status_code=400, detail="Only JPG and PNG images are supported")

    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File too large (max 10MB)")

    background_bytes = None
    if bg_image is not None:
        if bg_image.content_type not in ['image/jpeg', 'image/png', 'image/jpg']:
            raise HTTPException(status_code=400, detail="Background must be a JPG or PNG image")
        background_bytes = await bg_image.read(MAX_UPLOAD_BYTES + 1)
        if len(background_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail="Background image too large (max 10MB)")
    elif bg_color not in BACKGROUND_COLORS:
        raise HTTPException(status_code=400,
                          detail=f"Invalid background color. Choose from: {list(BACKGROUND_COLORS.keys())}")

    try:
        # Process image
        processed_bytes, mask_base64 = process_image(image_bytes, bg_color, background_bytes)

        # Encode result
        result_base64 = base64.b64encode(processed_bytes).decode('utf-8')

        return JSONResponse(content={
            "success": True,
            "image": result_base64,
            "mask": mask_base64,
            "bg_color": bg_color,
            "background_mode": "image" if background_bytes is not None else "color",
            "message": "ID photo generated successfully!"
        })

    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy" if model is not None else "unavailable",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "checkpoint": str(MODEL_CHECKPOINT),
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
