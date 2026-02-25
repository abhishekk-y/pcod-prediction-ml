@echo off
REM ============================================================
REM PCOD PREDICTION ML - GITHUB SETUP GUIDE
REM ============================================================
REM Follow these steps to push to GitHub

setlocal enabledelayedexpansion
cls

echo.
echo ============================================================
echo   GITHUB SETUP - CLEAN REPOSITORY
echo ============================================================
echo.
echo Your project is ready to push to GitHub!
echo.
echo WHAT'S INCLUDED (Clean Code):
echo   - All source code (train_models.py, etc.)
echo   - Documentation (README, SETUP, guides)
echo   - Configuration (requirements.txt, .gitignore)
echo   - Batch automation scripts
echo.
echo WHAT'S EXCLUDED (Large Files - Not on GitHub):
echo   - merged_dataset/ (12,534 images - too large)
echo   - models/ (trained .h5 files - users can train)
echo   - results/ (output visualizations - users can generate)
echo   - archive (1)/ and DATASET2/ (original data)
echo.
echo Repository size: ~50 KB (no large files)
echo.
echo ============================================================
echo   STEP 1: CREATE GITHUB REPOSITORY
echo ============================================================
echo.
echo 1. Go to https://github.com/new
echo 2. Repository name: pcos-prediction-ml
echo 3. Description: PCOD Prediction using Deep Learning
echo 4. Choose: Public (so others can see it)
echo 5. Do NOT initialize with README (we have one)
echo 6. Click "Create repository"
echo.
pause

echo ============================================================
echo   STEP 2: SETUP REMOTE
echo ============================================================
echo.
echo OPTION A: HTTPS (Easier - uses Personal Access Token)
echo.
echo Run this command:
echo   git remote add origin https://github.com/YOUR_USERNAME/pcos-prediction-ml.git
echo.
echo Replace YOUR_USERNAME with your GitHub username.
echo.
pause

echo ============================================================
echo   STEP 3: PUSH TO GITHUB
echo ============================================================
echo.

REM Get GitHub username
set /p username="Enter your GitHub username: "

REM Add remote
git remote add origin https://github.com/%username%/pcos-prediction-ml.git

REM Push
echo.
echo Pushing to GitHub...
echo.
git push -u origin main

if errorlevel 1 (
    echo.
    echo ERROR: Push failed!
    echo.
    echo Possible issues:
    echo   1. Username is incorrect
    echo   2. No internet connection
    echo   3. GitHub Personal Access Token needed
    echo.
    echo For HTTPS authentication:
    echo   - Go to https://github.com/settings/tokens
    echo   - Create new token (repo scope)
    echo   - When prompted for password, paste the token
    echo.
) else (
    echo.
    echo ============================================================
    echo   SUCCESS!
    echo ============================================================
    echo.
    echo Your project is now on GitHub!
    echo.
    echo View at: https://github.com/%username%/pcos-prediction-ml
    echo.
    echo Share the URL with collaborators or teams.
    echo.
)

pause
