# INSTALLATION & SETUP GUIDE

## Prerequisites

- Python 3.8+
- pip (Python package manager)
- 8+ GB RAM
- 20+ GB disk space
- Optional: CUDA 11.8+ for GPU acceleration

---

## Step-by-Step Installation

### 1. Clone Repository (After GitHub Push)
```bash
git clone https://github.com/YOUR_USERNAME/pcod-prediction-ml.git
cd pcod-prediction-ml
```

Or if cloning locally from your system:
```bash
cd c:\Users\LENOVO\Desktop\AAYUSGH\pcos-prediction-ml
```

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

**Dependencies installed**:
- TensorFlow/Keras - Deep learning framework
- NumPy - Numerical computing
- Pandas - Data processing
- Matplotlib - Visualization
- Seaborn - Statistical visualization
- Scikit-learn - ML utilities
- OpenCV - Image processing
- Pillow - Image handling
- Scipy - Scientific computing

### 3. Merge Datasets (If not already done)

From CMD/PowerShell:
```bash
mkdir merged_dataset\infected merged_dataset\notinfected

# Windows PowerShell
Copy-Item "archive (1)\dataset\infected\*" "merged_dataset\infected\" -Force
Copy-Item "archive (1)\dataset\notinfected\*" "merged_dataset\notinfected\" -Force
Copy-Item "DATASET2\PCOS\infected\*" "merged_dataset\infected\" -Force
Copy-Item "DATASET2\PCOS\notinfected\*" "merged_dataset\notinfected\" -Force
```

Or run the command (all one line):
```cmd
mkdir merged_dataset\infected merged_dataset\notinfected & xcopy "archive (1)\dataset\infected\*" "merged_dataset\infected\" /Y & xcopy "archive (1)\dataset\notinfected\*" "merged_dataset\notinfected\" /Y & xcopy "DATASET2\PCOS\infected\*" "merged_dataset\infected\" /Y & xcopy "DATASET2\PCOS\notinfected\*" "merged_dataset\notinfected\" /Y
```

### 4. Run Training

```bash
python train_models.py
```

**What happens**:
- Loads merged dataset
- Trains ResNet50, EfficientNetB3, VGG16, InceptionV3
- Saves models to `models/` directory
- Generates 7+ visualization graphs
- Outputs metrics to `results/results.json`

**Output files created**:
```
models/
  ├── ResNet50.h5
  ├── EfficientNetB3.h5
  ├── VGG16.h5
  └── InceptionV3.h5

results/
  ├── results.json
  ├── 01_model_comparison.png
  ├── 02_confusion_matrices.png
  ├── 03_roc_curves.png
  ├── 04_detailed_metrics.png
  ├── 05_metrics_heatmap.png
  ├── 06_radar_chart.png
  └── 07_model_ranking.png
```

---

## Training Time Estimates

| Hardware | Time | Cost |
|----------|------|------|
| CPU (4 cores) | 10-12 hours | Free |
| GPU (6GB VRAM) | 2-3 hours | ~$1-5 (if cloud) |
| High-end GPU (24GB) | 30-45 min | ~$5-10 (if cloud) |

---

## Viewing Results

### 1. View Metrics (JSON)
```bash
# Windows
type results\results.json

# Linux/Mac
cat results/results.json
```

### 2. View Graphs
Open PNG files with any image viewer:
- `results/01_model_comparison.png` - Compare all models
- `results/02_confusion_matrices.png` - Error analysis
- `results/03_roc_curves.png` - ROC curves
- etc.

### 3. Python Analysis
```python
import json

with open('results/results.json') as f:
    metrics = json.load(f)

# View EfficientNetB3 results
efficient_net = metrics['EfficientNetB3']
print(f"Accuracy: {efficient_net['metrics']['accuracy']:.4f}")
print(f"ROC-AUC: {efficient_net['metrics']['roc_auc']:.4f}")
```

---

## Using Trained Models

### Load and Predict (Single Image)

```python
import tensorflow as tf
from PIL import Image
import numpy as np

# Load model
model = tf.keras.models.load_model('models/EfficientNetB3.h5')

# Load and preprocess image
img = Image.open('test_image.jpg').convert('RGB')
img = img.resize((224, 224))
img_array = np.array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)
confidence = prediction[0][0]
label = "INFECTED" if confidence > 0.5 else "NOT INFECTED"

print(f"Prediction: {label}")
print(f"Confidence: {confidence:.4f}")
```

### Batch Prediction

```python
from pathlib import Path
import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model('models/EfficientNetB3.h5')
image_folder = Path('test_images')

results = []
for img_path in image_folder.glob('*.jpg'):
    img = Image.open(img_path).convert('RGB').resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    pred = model.predict(img_array, verbose=0)[0][0]
    results.append({
        'image': img_path.name,
        'prediction': float(pred),
        'label': "INFECTED" if pred > 0.5 else "NOT INFECTED"
    })

for r in results:
    print(f"{r['image']}: {r['label']} ({r['prediction']:.2%})")
```

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'tensorflow'"

**Solution**: 
```bash
pip install tensorflow --upgrade
```

### Issue: Out of Memory (OOM)

**Solution 1**: Reduce batch size in `train_models.py`
```python
self.batch_size = 16  # instead of 32
```

**Solution 2**: Reduce image size
```python
self.img_size = (192, 192)  # instead of 224x224
```

### Issue: "CUDA out of memory"

**Solution**:
```bash
# Use CPU instead
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Or reduce batch size significantly
self.batch_size = 8
```

### Issue: Training is very slow

**Causes & Solutions**:
- Check if GPU is being used: `nvidia-smi`
- If CPU: Normal for CPU training (10-12 hours expected)
- Reduce number of epochs: Change `self.epochs = 20`
- Increase batch size: `self.batch_size = 64`

### Issue: Results folder is empty after training

**Solution**: 
- Check console output for errors
- Ensure `results/` directory exists
- Check available disk space

---

## Project Structure

```
pcos-prediction-ml/
├── train_models.py              ← Main script to run
├── requirements.txt             ← Dependencies list
├── README.md                    ← Full documentation
├── SETUP.md                     ← This file
├── GITHUB_PUSH.md              ← How to push to GitHub
├── .gitignore                  ← Git configuration
│
├── merged_dataset/             ← Input data (not in git)
│   ├── infected/              ← 6,381 PCOD images
│   └── notinfected/           ← 6,153 normal images
│
├── models/                     ← Output (not in git)
│   ├── ResNet50.h5
│   ├── EfficientNetB3.h5
│   ├── VGG16.h5
│   └── InceptionV3.h5
│
└── results/                    ← Analysis output (not in git)
    ├── results.json           ← Metrics
    ├── 01_model_comparison.png
    ├── 02_confusion_matrices.png
    ├── 03_roc_curves.png
    └── ... (7+ visualizations)
```

---

## Next Steps After Installation

1. **Run Training** 
   ```bash
   python train_models.py
   ```

2. **Check Results**
   - Open `results/` folder
   - View PNG graphs
   - Check `results.json` for metrics

3. **Select Best Model**
   - Compare models in visualization
   - Use highest accuracy model

4. **Deploy Model**
   - Load `.h5` file with TensorFlow
   - Create API/web service if needed
   - Convert to mobile format if needed

---

## Performance Expectations

After training completes:
- ✅ All models should exceed 90% accuracy
- ✅ ROC-AUC > 0.90 for all models
- ✅ Balanced precision-recall performance
- ✅ EfficientNetB3 usually performs best

---

## Getting Help

1. Check `README.md` for detailed documentation
2. Review error messages in console (very helpful!)
3. Check `requirements.txt` for dependency versions
4. Ensure dataset is properly merged before training

---

**Ready?** Run `python train_models.py` and watch it train! 🚀
