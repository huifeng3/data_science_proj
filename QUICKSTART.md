# AI ID Photo Generator - Quick Start Guide

## 🚀 Step-by-Step Instructions

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- CUDA GPU (optional, but recommended for training)

---

## Part 1: Setup & Training (source_code/)

### 1. Install Dependencies
```bash
cd source_code
pip install -r requirements.txt
```

### 2. Download Dataset
```bash
python 01_data_collection.py
```
This downloads the AIM-500 dataset (~500 images with masks).

### 3. Preprocess Data
```bash
python 02_data_preprocessing.py
```
This:
- Resizes images to 512×512
- Applies data augmentation
- Creates train/val/test splits
- Generates visualization of augmentations

### 4. Train the Model
```bash
python 03_model_training.py
```
Training details:
- 50 epochs (with early stopping)
- ~1-2 hours on GPU, ~6-8 hours on CPU
- Saves best model to `model/checkpoints/best_model.pth`
- Generates training curves in `results/`

### 5. Evaluate the Model
```bash
python 04_model_evaluation.py
```
This generates:
- Evaluation metrics (IoU, Dice, Accuracy)
- ROC curve
- Confusion matrix
- Sample predictions
- Qualitative results with different backgrounds

### 6. Test Inference
```bash
# Single image
python 05_inference.py --input your_photo.jpg --output result.png --bg blue

# All background colors
python 05_inference.py --input your_photo.jpg --output ./results --all
```

---

## Part 2: Deployment (application/)

### 1. Install Dependencies
```bash
cd application
pip install -r requirements.txt
```

### 2. Copy Trained Model
```bash
# From source_code directory
cp ../source_code/model/checkpoints/best_model.pth ./model_checkpoints/
```
Or update the path in `app.py`:
```python
MODEL_CHECKPOINT = Path(__file__).parent.parent / "source_code" / "model" / "checkpoints" / "best_model.pth"
```

### 3. Start the Server
```bash
python app.py
```

### 4. Open in Browser
Navigate to: **http://localhost:8000**

---

## 📊 Expected Results

### Model Performance (Test Set)
- **IoU**: ~0.85-0.92
- **Dice Score**: ~0.92-0.96
- **Accuracy**: ~0.95-0.98

### Processing Time
- **GPU**: ~0.5-1 second per image
- **CPU**: ~3-5 seconds per image

---

## 🎯 Usage Flow

1. **Upload** a photo (drag & drop or click)
2. **Select** background color (white/blue/red/light_blue)
3. **Click** "Generate ID Photo"
4. **Preview** the result
5. **Download** the final ID photo

---

## 🔧 Troubleshooting

### Issue: "Model checkpoint not found"
**Solution**: Train the model first (Part 1, Step 4) or download from the provided link.

### Issue: "CUDA out of memory"
**Solution**: Reduce `BATCH_SIZE` in `03_model_training.py` (try 4 or 2).

### Issue: "ModuleNotFoundError: No module named 'torch'"
**Solution**: Run `pip install -r requirements.txt` in the correct directory.

### Issue: Slow processing on CPU
**Solution**: This is expected. For production use, deploy on a GPU server.

---

## 📁 Project Structure

```
├── source_code/              # Data science pipeline
│   ├── 01_data_collection.py
│   ├── 02_data_preprocessing.py
│   ├── 03_model_training.py
│   ├── 04_model_evaluation.py
│   ├── 05_inference.py
│   ├── model/
│   │   └── unet.py
│   ├── utils/
│   │   ├── dataset.py
│   │   └── visualization.py
│   ├── data/                 # Created after running scripts
│   ├── model/checkpoints/    # Created after training
│   └── results/              # Created after evaluation
│
└── application/              # Deployment
    ├── app.py                # FastAPI server
    ├── static/
    │   └── index.html        # Frontend UI
    └── model_link.txt        # Link to trained model
```

---

## 📝 For Report Submission

### Required Visualizations (auto-generated)
1. `source_code/data/sample_augmentations.png` - Data augmentation examples
2. `source_code/data/data_distribution.png` - Dataset statistics
3. `source_code/results/training_curves.png` - Training progress
4. `source_code/results/evaluation_metrics.png` - Test metrics
5. `source_code/results/roc_curve.png` - ROC analysis
6. `source_code/results/confusion_matrix.png` - Confusion matrix
7. `source_code/results/test_predictions.png` - Sample predictions
8. `source_code/results/qualitative_results/` - Before/after examples

### Architecture Diagram
Run: `python generate_architecture_diagram.py`

---

## 🎓 Course Requirements Checklist

- ✅ Problem Definition
- ✅ Data Science Pipeline (Collection, Preprocessing, Modeling, Visualization)
- ✅ System Architecture & UI/UX
- ✅ Challenges Documented
- ✅ References Listed
- ✅ Source Code Organized
- ✅ Deployment Ready

---

## 📞 Support

For issues or questions, refer to:
- Project Report: `README_Report.md`
- Code Comments: Each script has detailed docstrings
- Course Materials: IERG4320/IEMS5726A Lecture Notes
