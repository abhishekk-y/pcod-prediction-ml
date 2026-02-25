@echo off
REM ============================================================
REM PCOD PREDICTION ML - COMPLETE AUTOMATION
REM ============================================================
REM One-click setup, training, and GitHub push

setlocal enabledelayedexpansion
cls

echo.
echo ============================================================
echo   PCOD PREDICTION ML - COMPLETE WORKFLOW
echo ============================================================
echo.
echo This script will:
echo   1. Set up the environment (Python, packages, dataset)
echo   2. Train 4 deep learning models on 12,534 ultrasound images
echo   3. Generate visualizations and metrics
echo   4. Push everything to GitHub
echo.
echo Total time: 2-3 hours (GPU) or 8-10 hours (CPU)
echo.
pause

REM Step 1: SETUP
echo.
echo ============================================================
echo   STEP 1: ENVIRONMENT SETUP
echo ============================================================
echo.
call SETUP.bat
if errorlevel 1 (
    echo Setup failed. Exiting.
    exit /b 1
)

REM Step 2: TRAINING
echo.
echo ============================================================
echo   STEP 2: MODEL TRAINING
echo ============================================================
echo.
call TRAIN.bat
if errorlevel 1 (
    echo Training failed. Exiting.
    exit /b 1
)

REM Step 3: GITHUB PUSH
echo.
echo ============================================================
echo   STEP 3: PUSHING TO GITHUB
echo ============================================================
echo.
pause
call PUSH_TO_GITHUB.bat
if errorlevel 1 (
    echo Push failed. Exiting.
    exit /b 1
)

echo.
echo ============================================================
echo   ALL COMPLETE!
echo ============================================================
echo.
echo Your PCOD prediction ML project is now:
echo   - Fully trained on 12,534 images
echo   - Has 4 deep learning models (ResNet50, EfficientNetB3, VGG16, InceptionV3)
echo   - Includes comprehensive visualizations and metrics
echo   - Pushed to GitHub with full history
echo.
echo Next steps:
echo   1. View on GitHub: https://github.com/YOUR_USERNAME/pcos-prediction-ml
echo   2. Share the repository URL with collaborators
echo   3. Use the trained models/ for deployment or further training
echo.

pause
