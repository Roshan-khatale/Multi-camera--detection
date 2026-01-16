@echo off
echo ========================================
echo  MTMCT System - Installation Script
echo ========================================
echo.

echo [1/5] Checking Python 3.10...
py -3.10 --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.10 not found!
    echo Please install Python 3.10 from: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo ✓ Python 3.10 detected

echo.
echo [2/5] Installing CUDA-enabled PyTorch...
py -3.10 -m pip install torch==2.2.0+cu118 torchvision==0.17.0+cu118 --index-url https://download.pytorch.org/whl/cu118 --quiet
if errorlevel 1 (
    echo WARNING: PyTorch installation failed. Trying again...
    py -3.10 -m pip install torch torchvision --quiet
)
echo ✓ PyTorch installed

echo.
echo [3/5] Installing dependencies...
py -3.10 -m pip install -r requirements.txt --quiet
echo ✓ Dependencies installed

echo.
echo [4/5] Verifying GPU availability...
py -3.10 test_gpu.py
if errorlevel 1 (
    echo WARNING: GPU test failed. System will run on CPU (slower).
) else (
    echo ✓ GPU detected and working!
)

echo.
echo [5/5] Downloading YOLOv8m model...
py -3.10 -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
echo ✓ YOLOv8m downloaded

echo.
echo ========================================
echo      Installation Complete! ✓
echo ========================================
echo.
echo To run the application:
echo   run_streamlit.bat
echo.
echo or manually:
echo   py -3.10 -m streamlit run app.py
echo.
pause
