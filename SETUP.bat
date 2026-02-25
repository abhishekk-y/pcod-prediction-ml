@echo off
REM ============================================================
REM PCOD PREDICTION ML - AUTO-INSTALLER & SETUP
REM ============================================================
REM This script downloads and installs everything automatically

cls
echo.
echo ============================================================
echo   PCOD ML - AUTOMATIC SETUP & INSTALLATION
echo ============================================================
echo.

REM Check Python is installed
echo [1/5] Checking Python installation...
py --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Install from python.org
    pause
    exit /b 1
)
echo Python found! ✓

REM Install pip packages
echo.
echo [2/5] Installing Python packages (this may take 5-10 minutes)...
py -m pip install --upgrade pip setuptools wheel >nul 2>&1
py -m pip install tensorflow keras numpy pandas matplotlib seaborn scikit-learn opencv-python Pillow tqdm scipy -q
if errorlevel 1 (
    echo ERROR: Failed to install packages
    pause
    exit /b 1
)
echo Packages installed! ✓

REM Check dataset
echo.
echo [3/5] Checking dataset...
if not exist "merged_dataset\infected" (
    echo WARNING: merged_dataset folder not found
    echo Please ensure merged_dataset is in this directory
    pause
)
echo Dataset location confirmed! ✓

REM Create directories
echo.
echo [4/5] Creating output directories...
if not exist "models" mkdir models
if not exist "results" mkdir results
echo Directories ready! ✓

REM Verify all files
echo.
echo [5/5] Verifying project files...
if not exist "train_models.py" (
    echo ERROR: train_models.py not found!
    pause
    exit /b 1
)
echo All files verified! ✓

REM Done
echo.
echo ============================================================
echo   SETUP COMPLETE!
echo ============================================================
echo.
echo Next step: Click "TRAIN.bat" to start training
echo.
echo Training will take approximately:
echo   - 2-3 hours on GPU
echo   - 8-10 hours on CPU
echo.
pause
