@echo off
REM ============================================================
REM PCOD PREDICTION ML - GITHUB PUSH
REM ============================================================
REM Automatically pushes trained models and results to GitHub

setlocal enabledelayedexpansion
cls

echo.
echo ============================================================
echo   PCOD ML - GITHUB PUSH
echo ============================================================
echo.

REM Check if .git exists
if not exist ".git" (
    echo ERROR: Git repository not initialized!
    echo Please run: git init
    echo Then: git remote add origin https://github.com/YOUR_USERNAME/pcos-prediction-ml.git
    pause
    exit /b 1
)

REM Check git configuration
git config user.email > nul 2>&1
if errorlevel 1 (
    echo ERROR: Git not configured!
    echo Please run:
    echo   git config --global user.name "Your Name"
    echo   git config --global user.email "your.email@example.com"
    pause
    exit /b 1
)

echo Preparing to push to GitHub...
echo.

REM Add all files
echo [1/4] Adding files...
git add .
if errorlevel 1 (
    echo ERROR: Failed to add files
    pause
    exit /b 1
)

REM Create commit message with timestamp
echo [2/4] Committing changes...
for /f "tokens=2-4 delims=/ " %%a in ('date /t') do (set mydate=%%c-%%a-%%b)
for /f "tokens=1-2 delims=/:" %%a in ('time /t') do (set mytime=%%a.%%b)
set timestamp=%mydate% %mytime%

git commit -m "PCOD ML Training Complete - %timestamp%"
if errorlevel 1 (
    echo No changes to commit or error occurred
)

REM Push to GitHub
echo [3/4] Pushing to GitHub...
git push -u origin main
if errorlevel 1 (
    echo Trying 'master' branch...
    git push -u origin master
    if errorlevel 1 (
        echo ERROR: Failed to push to GitHub
        echo Check:
        echo   1. Internet connection
        echo   2. Remote URL: git remote -v
        echo   3. Authentication: GitHub token or SSH key
        pause
        exit /b 1
    )
)

echo [4/4] Verifying push...
echo.
echo ============================================================
echo   PUSH SUCCESSFUL!
echo ============================================================
echo.

REM Show repository info
git remote -v
echo.
echo Your project is now on GitHub!
echo.
echo View at:
echo   https://github.com/%username%/pcos-prediction-ml
echo.
echo Files pushed:
echo   - Source code (train_models.py, etc.)
echo   - Documentation (README, SETUP, PROJECT_SUMMARY)
echo   - Trained models/ directory
echo   - Results/ directory with visualizations
echo.

pause
