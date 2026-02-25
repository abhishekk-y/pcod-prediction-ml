#!/bin/bash
# PUSH_TO_GITHUB.sh

# ============================================================
# PUSH PCOD ML PROJECT TO GITHUB
# ============================================================

# STEP 1: Create new repository on GitHub
# Go to: https://github.com/new
# Settings:
#   - Repository name: pcod-prediction-ml
#   - Description: PCOD Detection using Deep Learning (ResNet50, EfficientNetB3, VGG16, InceptionV3)
#   - Public or Private (your choice)
#   - DO NOT initialize with README
# Click "Create repository"

# STEP 2: Copy your repository URL
# https://github.com/YOUR_USERNAME/pcod-prediction-ml.git

# STEP 3: Run these commands (replace YOUR_USERNAME)

cd "c:\Users\LENOVO\Desktop\AAYUSGH\pcos-prediction-ml"

# Add remote repository
git remote add origin https://github.com/YOUR_USERNAME/pcod-prediction-ml.git

# Rename branch to main
git branch -M main

# Push to GitHub
git push -u origin main

# Verify
git remote -v
git log --oneline

# ============================================================
# DONE! Your repository is on GitHub
# ============================================================
