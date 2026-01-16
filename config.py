"""
Configuration file for Multi-Camera Multi-Target Tracking System
"""
import torch
import os

# ============================================================================
# VIDEO SETTINGS
# ============================================================================
VIDEO_PATHS = {
    'cam1': 'cam1.mp4',
    'cam2': 'cam2.mp4'
}

# ============================================================================
# DEVICE SETTINGS
# ============================================================================
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"[CONFIG] Using device: {DEVICE}")

if DEVICE == 'cpu':
    print("\n" + "="*60)
    print("⚠️  WARNING: CUDA not available - running on CPU only!")
    print("   This will be VERY SLOW (~1-3 FPS instead of 15-20 FPS)")
    print("   See GPU_SETUP.md for instructions to enable GPU support")
    print("="*60 + "\n")

# ============================================================================
# YOLOV8 DETECTOR SETTINGS
# ============================================================================
YOLO_MODEL = 'yolov8m.pt'  # Using medium model for better accuracy (was yolov8n)
YOLO_CONF_THRESHOLD = 0.52  # Lower to maintain tracks (was 0.55)
YOLO_IOU_THRESHOLD = 0.45  # NMS IOU threshold
PERSON_CLASS_ID = 0        # COCO class ID for 'person'

# ============================================================================
# BYTETRACK SETTINGS - ULTRA-AGGRESSIVE FOR STABLE TRACKING
# ============================================================================
TRACK_THRESH = 0.45        # VERY LOW - prevent track loss (was 0.55)
TRACK_BUFFER = 90          # TRIPLED from 30 - keep tracks much longer
MATCH_THRESH = 0.6         # Lower from 0.7 - easier matching
FRAME_RATE = 30            # Video frame rate (will be auto-detected)
MIN_DETECTION_CONFIDENCE = 0.5  # Accept lower confidence (was 0.6)

# ============================================================================
# REID ENCODER SETTINGS
# ============================================================================
REID_MODEL = 'osnet_ain_x1_0'   # BEST! Attention-enhanced OSNet - Fast + Accurate
REID_WEIGHTS = None             # None = use pretrained weights
REID_BATCH_SIZE = 32            # Batch size for feature extraction
REID_IMG_SIZE = (256, 128)      # Height, Width for ReID input

# Feature dimension based on model
REID_FEATURE_DIM = {
    'osnet_x1_0': 512,
    'osnet_ain_x1_0': 512,  # Same as OSNet but with attention (better quality)
    'resnet50': 2048
}[REID_MODEL]

# ============================================================================
# GLOBAL TRACKER SETTINGS - PHASES 2 & 3: TEMPORAL + FEATURES
# ============================================================================
SIMILARITY_THRESHOLD = 0.68     # Optimized for OSNet_ain
GALLERY_MAX_SIZE = 500          # Large gallery capacity
GALLERY_UPDATE_ALPHA = 0.85     # Feature update rate

# Phase 3: Multi-Feature Storage
MAX_FEATURES_PER_ID = 10        # Store last 10 features (not average!)
FEATURE_DECAY_FACTOR = 0.9      # Weight recent features higher
USE_MAX_SIMILARITY = True       # Use max across all features (not average)

# Phase 2: Temporal Smoothing
TEMPORAL_WINDOW = 5             # Smooth IDs over 5 frames
MIN_CONFIRMATION_FRAMES = 3     # Require 3 frames before assigning new ID
ID_SWITCH_PENALTY = 0.05        # Penalize ID switches (prefer stability)

# Re-entry and Persistence
REENTRY_WINDOW = 999999         # INFINITE - never forget
MIN_CONFIDENCE_FOR_GALLERY = 0.50
ENABLE_PERSISTENT_GALLERY = False  # Disabled during testing
GALLERY_SAVE_PATH = 'persistent_gallery.pkl'

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================
DISPLAY_WIDTH = 1920        # Total display width
DISPLAY_HEIGHT = 540        # Height per camera view
STACK_MODE = 'horizontal'   # 'horizontal' or 'vertical'
SHOW_FPS = True
BBOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# Color palette for global IDs (BGR format for OpenCV)
COLORS = [
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Yellow
    (128, 0, 128),    # Purple
    (255, 165, 0),    # Orange
    (0, 128, 128),    # Teal
    (128, 128, 0),    # Olive
]

# ============================================================================
# LOGGING & DEBUG
# ============================================================================
VERBOSE = True              # Print detailed logs
SAVE_OUTPUT = False         # Save output video (set to True if needed)
OUTPUT_PATH = 'output.mp4'  # Output video path if SAVE_OUTPUT is True
