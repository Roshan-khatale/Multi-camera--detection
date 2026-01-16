"""
Quick GPU test script
Verifies CUDA is available and working
"""
import torch

print("="*50)
print(" GPU Verification Test")
print("="*50)

print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print("\n✓ GPU is ready for use!")
    exit(0)
else:
    print("\n⚠ No GPU detected. System will run on CPU.")
    print("Install CUDA from: https://developer.nvidia.com/cuda-downloads")
    exit(1)
