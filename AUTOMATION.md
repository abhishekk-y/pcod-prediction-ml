# Automated Batch Files Guide

## Quick Start

Three batch files are provided for automation:

### 1. **SETUP.bat** - Installation & Configuration
**For:** First-time setup only

**Does:**
- Verifies Python 3.8+
- Installs TensorFlow, Keras, and all dependencies
- Checks dataset exists (merged_dataset folder)
- Creates models/ and results/ directories
- Validates all files

```batch
double-click SETUP.bat
```

**Output:** "Setup successful! Click TRAIN.bat to start training"

---

### 2. **TRAIN.bat** - Model Training
**For:** Running the training pipeline

**Does:**
- Loads 12,534 ultrasound images
- Trains 4 deep learning models:
  - ResNet50 (50-layer residual network)
  - EfficientNetB3 (efficient compound scaling)
  - VGG16 (sequential 16-layer)
  - InceptionV3 (multi-scale parallel)
- Generates visualizations (7+ PNG files)
- Saves metrics (results/results.json)
- Saves trained models (models/*.h5)

```batch
double-click TRAIN.bat
```

**Time:**
- GPU: 2-3 hours
- CPU: 8-10 hours

**Output:**
- models/ folder with 4 .h5 files (~50-200 MB each)
- results/ folder with graphs and metrics

---

### 3. **PUSH_TO_GITHUB.bat** - GitHub Upload
**For:** Pushing to GitHub after training

**Does:**
- Adds all trained models and results
- Commits with timestamp
- Pushes to GitHub main/master branch
- Shows repository URL

**Requirements:**
```
1. Git installed and configured:
   git config --global user.name "Your Name"
   git config --global user.email "your@email.com"

2. GitHub remote configured:
   git remote add origin https://github.com/YOUR_USERNAME/pcos-prediction-ml.git
```

```batch
double-click PUSH_TO_GITHUB.bat
```

**Output:** "Push successful! View at: https://github.com/YOUR_USERNAME/pcos-prediction-ml"

---

### 4. **RUN_ALL.bat** - Complete Automation
**For:** One-click full workflow (both new and repeat runs)

**Does:**
- Calls SETUP.bat
- Calls TRAIN.bat  
- Calls PUSH_TO_GITHUB.bat

**Total Time:** 2-3 hours (GPU) + ~5 minutes (push) = **2.5-3.5 hours**

```batch
double-click RUN_ALL.bat
```

---

## Workflow Options

### Fresh Start (First Time)
```
1. Click SETUP.bat
2. Click TRAIN.bat
3. Click PUSH_TO_GITHUB.bat
```

### Just Training (Dataset & Environment Already Ready)
```
1. Click TRAIN.bat
2. Click PUSH_TO_GITHUB.bat
```

### Automated Everything
```
1. Click RUN_ALL.bat
2. Wait (2-10 hours depending on GPU)
3. Done!
```

---

## Expected Outputs

### After TRAIN.bat completes:

**models/ folder (in same directory):**
```
models/
  ├── ResNet50.h5 (~150 MB)
  ├── EfficientNetB3.h5 (~50 MB)
  ├── VGG16.h5 (~200 MB)
  └── InceptionV3.h5 (~100 MB)
```

**results/ folder:**
```
results/
  ├── 01_model_comparison.png       (accuracy graph)
  ├── 02_loss_curves.png           (training/validation loss)
  ├── 03_confusion_matrices.png    (all 4 models)
  ├── 04_roc_curves.png            (ROC-AUC all models)
  ├── 05_precision_recall.png      (P/R curves)
  ├── 06_training_time.png         (time comparison)
  ├── 07_metrics_table.png         (detailed metrics)
  └── results.json                 (raw metrics data)
```

---

## Troubleshooting

### SETUP.bat issues:

**"Python not found"**
- Install Python from python.org
- During installation, CHECK "Add Python to PATH"
- Restart command prompt and try again

**"Permission denied"**
- Run as Administrator: Right-click SETUP.bat → "Run as administrator"

**"ModuleNotFoundError"**
- Run: `pip install --upgrade pip`
- Then: `pip install -r requirements.txt`
- Then try TRAIN.bat again

---

### TRAIN.bat issues:

**"Dataset not found"**
- Ensure merged_dataset/ folder exists with:
  - merged_dataset/infected/ (6,381 images)
  - merged_dataset/notinfected/ (6,153 images)
- If missing, return to SETUP.bat or see README.md

**"Out of Memory"**
- Reduce batch size in train_models.py (line 35): `batch_size = 16`
- Training will be slower but use less RAM

**"Training is very slow"**
- This is normal on CPU (8-10 hours expected)
- For GPU acceleration, install CUDA and cuDNN
- See README.md "System Requirements" section

---

### PUSH_TO_GITHUB.bat issues:

**"ERROR: Git repository not initialized"**
- Run: `git init`
- Run: `git remote add origin https://github.com/YOUR_USERNAME/pcos-prediction-ml.git`
- Then try PUSH_TO_GITHUB.bat again

**"Authentication failed"**
- For HTTPS: Use GitHub Personal Access Token instead of password
  - https://github.com/settings/tokens
  - When prompted, paste token instead of password
- For SSH: Set up SSH key
  - https://docs.github.com/en/authentication/connecting-to-github-with-ssh

**"Repository not found"**
- Check remote URL: `git remote -v`
- Verify URL is correct: `https://github.com/YOUR_USERNAME/pcos-prediction-ml.git`
- Or: `git@github.com:YOUR_USERNAME/pcos-prediction-ml.git`

---

## File Locations

All files are in: `c:\Users\LENOVO\Desktop\AAYUSGH\pcos-prediction-ml\`

```
pcos-prediction-ml/
  ├── SETUP.bat                    (Run first)
  ├── TRAIN.bat                    (Run second)
  ├── PUSH_TO_GITHUB.bat           (Run third)
  ├── RUN_ALL.bat                  (Run all three)
  ├── AUTOMATION.md                (This file)
  │
  ├── train_models.py              (Main training script)
  ├── train_simple.py              (Backup script)
  ├── requirements.txt             (Dependencies)
  │
  ├── README.md                    (Full documentation)
  ├── SETUP.md                     (Detailed setup guide)
  ├── GITHUB_PUSH.md               (GitHub instructions)
  ├── PROJECT_SUMMARY.md           (Project overview)
  │
  ├── merged_dataset/              (12,534 training images)
  │   ├── infected/                (6,381 images)
  │   └── notinfected/             (6,153 images)
  │
  ├── models/                      (Output folder - created by TRAIN.bat)
  │   ├── ResNet50.h5
  │   ├── EfficientNetB3.h5
  │   ├── VGG16.h5
  │   └── InceptionV3.h5
  │
  └── results/                     (Output folder - created by TRAIN.bat)
      ├── 01-07 PNG files
      └── results.json
```

---

## Next Steps After Training

1. **View Results:**
   - Open `results/01_model_comparison.png` to see accuracy comparison
   - Open `results/results.json` for detailed metrics

2. **Share Your Project:**
   - GitHub URL: `https://github.com/YOUR_USERNAME/pcos-prediction-ml`
   - Share with collaborators or team

3. **Deploy Models:**
   - Use .h5 files for inference/predictions
   - See README.md "Model Usage" section

4. **Improve Performance:**
   - Try hyperparameter tuning (learning rate, batch size)
   - Collect more training data
   - Experiment with different architectures

---

## Support

For issues:
1. Check README.md troubleshooting section
2. Verify dataset exists and is not corrupted
3. Check Python version: `python --version` (should be 3.8+)
4. Check dependencies: `pip list`
5. Check disk space (need ~1 GB for models and results)

---

**Last Updated:** 2024
**Dataset:** 12,534 PCOS ultrasound images
**Models:** ResNet50, EfficientNetB3, VGG16, InceptionV3
