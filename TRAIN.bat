@echo off
REM ============================================================
REM PCOD PREDICTION ML - AUTO-TRAINER
REM ============================================================
REM Click this to start training - runs all 4 models automatically

setlocal enabledelayedexpansion
cls

echo.
echo ============================================================
echo   PCOD ML - TRAINING PIPELINE
echo ============================================================
echo.
echo Dataset: 12,534 images
echo Models:  ResNet50, EfficientNetB3, VGG16, InceptionV3
echo.
echo Estimated time:
echo   GPU: 2-3 hours
echo   CPU: 8-10 hours
echo.
echo ============================================================
echo.

REM Check if dataset exists
if not exist "merged_dataset\infected" (
    echo ERROR: Dataset not found!
    echo Please run SETUP.bat first and ensure merged_dataset exists
    pause
    exit /b 1
)

REM Run training with timestamp
echo Starting training at %date% %time%
echo.

py train_models.py

REM Check if training completed
if errorlevel 0 (
    echo.
    echo ============================================================
    echo   TRAINING COMPLETE!
    echo ============================================================
    echo.
    echo Results saved to:
    echo   - models/        (4 trained .h5 files)
    echo   - results/       (visualizations and metrics)
    echo.
    echo View results:
    echo   1. Open results/ folder to see graphs
    echo   2. Open results/results.json for metrics
    echo   3. Check README.md for interpretation
    echo.
    echo Next step: Click "PUSH_TO_GITHUB.bat"
    echo.
) else (
    echo.
    echo ERROR: Training failed!
    echo Check the error messages above
    echo.
)

pause
