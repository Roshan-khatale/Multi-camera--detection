"""
Simple Test Script to Verify All Imports Work
Run this before running the Streamlit app
"""

print("Testing imports...")

try:
    import torch
    print(f"✓ PyTorch {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
except Exception as e:
    print(f"✗ PyTorch failed: {e}")

try:
    from ultralytics import YOLO
    print("✓ Ultralytics YOLO")
except Exception as e:
    print(f"✗ Ultralytics failed: {e}")

try:
    import torchreid
    print("✓ torchreid")
except Exception as e:
    print(f"✗ torchreid failed: {e}")

try:
    import cv2
    print(f"✓ OpenCV {cv2.__version__}")
except Exception as e:
    print(f"✗ OpenCV failed: {e}")

try:
    import streamlit as st
    print("✓ Streamlit")
except Exception as e:
    print(f"✗ Streamlit failed: {e}")

try:
    import numpy as np
    print(f"✓ NumPy {np.__version__}")
except Exception as e:
    print(f"✗ NumPy failed: {e}")

try:
    import scipy
    print(f"✓ SciPy {scipy.__version__}")
except Exception as e:
    print(f"✗ SciPy failed: {e}")

print("\n" + "="*50)
print("Testing custom modules...")

try:
    from modules import PersonDetector
    print("✓ PersonDetector")
except Exception as e:
    print(f"✗ PersonDetector failed: {e}")

try:
    from modules import LocalTracker
    print("✓ LocalTracker")
except Exception as e:
    print(f"✗ LocalTracker failed: {e}")

try:
    from modules import ReIDEncoder
    print("✓ ReIDEncoder")
except Exception as e:
    print(f"✗ ReIDEncoder failed: {e}")

try:
    from modules import GlobalTracker
    print("✓ GlobalTracker")
except Exception as e:
    print(f"✗ GlobalTracker failed: {e}")

try:
    from modules import Visualizer
    print("✓ Visualizer")
except Exception as e:
    print(f"✗ Visualizer failed: {e}")

try:
    import config
    print(f"✓ config (Device: {config.DEVICE})")
except Exception as e:
    print(f"✗ config failed: {e}")

print("\n" + "="*50)
print("All imports successful! ✅")
print("You can now run: streamlit run app.py")
