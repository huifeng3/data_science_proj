# AI ID Photo Generator - Project Report

## Course: IERG4320/IEMS5726A Data Science in Practice
## Group: GroupXX
## Date: December 2026

---

## 1. Problem Definition

### What problem does our application solve?

Taking a proper ID photo traditionally requires:
- Going to a photo studio
- Wearing formal clothing
- Paying for the service
- Waiting for processed results

Our **AI ID Photo Generator** solves this by allowing users to:
- Take a casual selfie at home
- Automatically remove the background using deep learning
- Replace it with standard ID photo background colors (white/blue/red)
- Download a professional-looking ID photo instantly

**Input**: A casual photo of a person (selfie, webcam photo, etc.)
**Output**: A professional ID photo with clean background in the chosen color

---

## 2. Data Science Pipeline

### 2.1 Data Collection

**Dataset**: AIM-500 (Automatic Image Matting)
- 500 natural images with pixel-level alpha matte annotations
- Source: https://github.com/nicolefinnie/datasets-aim500
- Each image contains: original photo + foreground/background mask

**Data Split**:
- Training: 80% (400 images)
- Validation: 10% (50 images)
- Test: 10% (50 images)

### 2.2 Data Preprocessing

1. **Image Standardization**
   - Resize all images to 512×512 pixels
   - Convert alpha mattes to binary masks (threshold > 0.5)

2. **Data Augmentation** (Training set only)
   - Random horizontal flip (p=0.5)
   - Random vertical flip (p=0.3)
   - Random rotation (±15°)
   - Color jitter (brightness, contrast, saturation ±20%)
   - Random affine transformation

3. **Normalization**
   - ImageNet mean/std normalization
   - μ = [0.485, 0.456, 0.406], σ = [0.229, 0.224, 0.225]

### 2.3 Data Modeling

**Model Architecture**: U-Net with ResNet34 Backbone

```
Input (3×512×512)
    ↓
Encoder (ResNet34 pretrained on ImageNet)
    ├─ Conv1 + BN + ReLU + MaxPool → 64×128×128
    ├─ Layer1 → 64×128×128
    ├─ Layer2 → 128×64×64
    ├─ Layer3 → 256×32×32
    └─ Layer4 → 512×16×16
    ↓
Bottleneck (DoubleConv) → 1024×16×16
    ↓
Decoder (with skip connections)
    ├─ Up4 + Concat(e4) + DoubleConv → 512×32×32
    ├─ Up3 + Concat(e3) + DoubleConv → 256×64×64
    ├─ Up2 + Concat(e2) + DoubleConv → 128×128×128
    └─ Up1 + Concat(e1) + DoubleConv → 64×256×256
    ↓
Final Conv (1×1) + Sigmoid → 1×512×512
```

**Training Configuration**:
- Loss: Combined BCE + Dice Loss (weights: 1.0 each)
- Optimizer: Adam (lr=1e-4, weight_decay=1e-5)
- Scheduler: ReduceLROnPlateau (factor=0.5, patience=5)
- Batch size: 8
- Epochs: 50 (with early stopping patience=10)
- Device: GPU (CUDA) / CPU fallback

**Why U-Net?**
- Encoder-decoder architecture is ideal for segmentation
- Skip connections preserve spatial details
- ResNet34 backbone provides strong feature extraction
- Proven effective in medical imaging and matting tasks

### 2.4 Data Visualization

We generated the following visualizations:
1. **Sample augmentations**: Showing original vs. augmented images
2. **Data distribution**: Train/val/test split statistics
3. **Training curves**: Loss, IoU, Dice, and learning rate over epochs
4. **Evaluation metrics**: Bar chart of test set performance
5. **ROC curve**: Model discrimination ability
6. **Confusion matrix**: Pixel-level classification accuracy
7. **Sample predictions**: Side-by-side comparison of input/output

---

## 3. System Architecture and UI/UX

### 3.1 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      Frontend                            │
│  ┌──────────────────────────────────────────────────┐  │
│  │  HTML5 + CSS3 + Vanilla JavaScript               │  │
│  │  - Drag & Drop Upload                            │  │
│  │  - Color Selection UI                            │  │
│  │  - Real-time Preview                             │  │
│  └────────────────────┬─────────────────────────────┘  │
│                       │ HTTP POST /api/upload           │
└───────────────────────┼─────────────────────────────────┘
                        │
┌───────────────────────┼─────────────────────────────────┐
│                    Backend                                │
│  ┌────────────────────▼──────────────────────────────┐  │
│  │  FastAPI Server (Python)                          │  │
│  │  - POST /api/upload  → Process image              │  │
│  │  - GET  /api/health  → Status check               │  │
│  │  - GET  /api/colors  → Color options              │  │
│  └────────────────────┬──────────────────────────────┘  │
│                       │                                  │
│  ┌────────────────────▼──────────────────────────────┐  │
│  │  U-Net Model (PyTorch)                            │  │
│  │  - Input: 3×512×512 RGB image                    │  │
│  │  - Output: 1×512×512 segmentation mask           │  │
│  └───────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### 3.2 UI/UX Design Principles

1. **Simplicity**: One-click workflow (Upload → Select Color → Generate → Download)
2. **Visual Feedback**: Real-time preview, loading spinner, status messages
3. **Responsive**: Works on desktop and mobile devices
4. **Privacy**: All processing done server-side, no data stored

---

## 4. Challenges

### Challenge 1: Limited Training Data
**Problem**: AIM-500 only has 500 images, which is small for deep learning.
**Solution**: Extensive data augmentation (flips, rotations, color jitter) effectively increased the training set to 1,200+ samples.

### Challenge 2: Class Imbalance
**Problem**: Background pixels vastly outnumber foreground (person) pixels.
**Solution**: Combined BCE + Dice Loss. Dice Loss is specifically designed for imbalanced segmentation tasks.

### Challenge 3: Edge Quality
**Problem**: Hair and fine details are difficult to segment accurately.
**Solution**: U-Net's skip connections preserve high-resolution features from the encoder, improving edge quality.

### Challenge 4: Real-time Processing
**Problem**: Users expect fast results.
**Solution**: Model optimization (ResNet34 backbone is lightweight) and efficient PyTorch inference pipeline achieve ~1 second processing time on GPU.

---

## 5. References

### Third-Party Libraries Used:
1. **PyTorch** (https://pytorch.org/) - Deep learning framework
2. **TorchVision** (https://pytorch.org/vision/) - Pre-trained models and transforms
3. **FastAPI** (https://fastapi.tiangolo.com/) - Web framework
4. **Pillow** (https://python-pillow.org/) - Image processing
5. **NumPy** (https://numpy.org/) - Numerical computing
6. **Matplotlib** (https://matplotlib.org/) - Data visualization
7. **scikit-learn** (https://scikit-learn.org/) - Evaluation metrics
8. **Uvicorn** (https://www.uvicorn.org/) - ASGI server

### Datasets:
1. **AIM-500**: https://github.com/nicolefinnie/datasets-aim500

### Papers:
1. Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015
2. He et al., "Deep Residual Learning for Image Recognition", CVPR 2016

---

## 6. How to Run

### Prerequisites
- Python 3.8+
- CUDA GPU (optional, for faster training)

### Installation

```bash
# Install source_code dependencies
cd source_code
pip install -r requirements.txt

# Install application dependencies
cd ../application
pip install -r requirements.txt
```

### Training

```bash
# Step 1: Download dataset
cd source_code
python 01_data_collection.py

# Step 2: Preprocess data
python 02_data_preprocessing.py

# Step 3: Train model
python 03_model_training.py

# Step 4: Evaluate model
python 04_model_evaluation.py

# Step 5: Test inference
python 05_inference.py --input test_photo.jpg --output result.png --bg blue
```

### Deployment

```bash
# Start the web application
cd application
python app.py

# Open browser to http://localhost:8000
```

---

## Appendix: Project Structure

```
├── source_code/
│   ├── 01_data_collection.py        # Download AIM-500 dataset
│   ├── 02_data_preprocessing.py     # Data augmentation & preprocessing
│   ├── 03_model_training.py         # U-Net training loop
│   ├── 04_model_evaluation.py       # Test set evaluation
│   ├── 05_inference.py              # Inference pipeline
│   ├── model/
│   │   ├── __init__.py
│   │   └── unet.py                  # U-Net model architecture
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── dataset.py               # PyTorch Dataset/DataLoader
│   │   └── visualization.py         # Plotting utilities
│   ├── data/                        # Dataset (not included in submission)
│   ├── model/checkpoints/           # Trained model weights
│   ├── results/                     # Training logs & visualizations
│   └── requirements.txt
│
└── application/
    ├── app.py                       # FastAPI server
    ├── static/
    │   └── index.html               # Frontend UI
    └── requirements.txt
```
