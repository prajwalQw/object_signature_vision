@echo off
echo ==========================================
echo Advanced Object Recognition System Setup
echo ==========================================
echo.

REM Check Python version
python --version
echo.

REM Create virtual environment
echo Creating virtual environment...
python -m venv venv
echo Virtual environment created
echo.

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo Virtual environment activated
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip --quiet
echo Pip upgraded
echo.

REM Install dependencies
echo Installing dependencies (this may take a few minutes)...
pip install -r requirements_ui.txt --extra-index-url https://download.pytorch.org/whl/cpu --quiet
echo All dependencies installed
echo.

REM Create necessary directories
echo Creating project directories...
if not exist "data\raw" mkdir data\raw
if not exist "data\processed" mkdir data\processed
if not exist "data\masks" mkdir data\masks
if not exist "features" mkdir features
if not exist "signatures" mkdir signatures
echo Directories created
echo.

REM Verify installation
echo Verifying installation...
python -c "import cv2, torch, clip, gradio; print('All core libraries imported successfully')"
echo.

echo ==========================================
echo Setup Complete!
echo ==========================================
echo.
echo To launch the application:
echo   1. Activate virtual environment:
echo      venv\Scripts\activate.bat
echo   2. Run the app:
echo      python app.py
echo.
echo The app will open at: http://localhost:7860
echo.
pause