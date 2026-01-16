import sys
from pathlib import Path
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import Streamlit first (before torch-dependent modules)
import streamlit as st

# Lazy import to avoid Streamlit/PyTorch conflict
def lazy_imports():
    """Lazy load heavy modules to avoid Streamlit watcher issues"""
    import cv2
    import numpy as np
    import torch
    from modules import PersonDetector, LocalTracker, ReIDEncoder, GlobalTracker, Visualizer
    import config
    return cv2, np, torch, PersonDetector, LocalTracker, ReIDEncoder, GlobalTracker, Visualizer, config




def process_video_frames(cap1, cap2, detector, tracker1, tracker2, reid_encoder, global_tracker, visualizer, progress_bar, status_text, frame_placeholder, stats_placeholder, cv2, np, config, skip_frames=1):
    """
    Process video frames from both cameras
    
    Args:
        skip_frames: Process every Nth frame (1=all frames, 2=every other frame, etc.)
                    Higher values = faster processing but less smooth tracking
    """
    frame_count = 0
    fps_list = []
    
    while True:
        start_time = time.time()
        
        # Read frames from both cameras
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        
        # Break if either video ends
        if not ret1 or not ret2:
            break
        
        frame_count += 1
        
        # Skip frames for faster processing (if enabled)
        if skip_frames > 1 and frame_count % skip_frames != 0:
            continue
        
        # Update progress
        total_frames = min(int(cap1.get(cv2.CAP_PROP_FRAME_COUNT)), 
                          int(cap2.get(cv2.CAP_PROP_FRAME_COUNT)))
        if total_frames > 0:
            progress = min(frame_count / total_frames, 1.0)
            progress_bar.progress(progress)
        
        # ===== CAMERA 1 PROCESSING =====
        # Detect persons
        detections1 = detector.detect(frame1)
        
        # Track locally
        tracks1 = tracker1.update(detections1)
        
        # Extract ReID features
        bboxes1 = [t['bbox'] for t in tracks1]
        features1 = reid_encoder.extract_features(frame1, bboxes1) if len(bboxes1) > 0 else np.empty((0, config.REID_FEATURE_DIM))
        
        # Prepare tracks with features
        tracks1_with_features = []
        for i, track in enumerate(tracks1):
            track['feature'] = features1[i] if i < len(features1) else np.zeros(config.REID_FEATURE_DIM)
            tracks1_with_features.append(track)
        
        # ===== CAMERA 2 PROCESSING =====
        # Detect persons
        detections2 = detector.detect(frame2)
        
        # Track locally
        tracks2 = tracker2.update(detections2)
        
        # Extract ReID features
        bboxes2 = [t['bbox'] for t in tracks2]
        features2 = reid_encoder.extract_features(frame2, bboxes2) if len(bboxes2) > 0 else np.empty((0, config.REID_FEATURE_DIM))
        
        # Prepare tracks with features
        tracks2_with_features = []
        for i, track in enumerate(tracks2):
            track['feature'] = features2[i] if i < len(features2) else np.zeros(config.REID_FEATURE_DIM)
            tracks2_with_features.append(track)
        
        # ===== GLOBAL TRACKING =====
        camera_tracks = {
            'cam1': tracks1_with_features,
            'cam2': tracks2_with_features
        }
        
        global_assignments = global_tracker.update(camera_tracks, frame_id=frame_count)
        
        # ===== VISUALIZATION =====
        # Draw tracks on each frame
        frame1_vis = visualizer.draw_tracks(
            frame1,
            global_assignments.get('cam1', []),
            camera_label="Camera 1"
        )
        
        frame2_vis = visualizer.draw_tracks(
            frame2,
            global_assignments.get('cam2', []),
            camera_label="Camera 2"
        )
        
        # Stack frames
        combined_frame = visualizer.stack_frames(
            [frame1_vis, frame2_vis],
            mode=config.STACK_MODE
        )
        
        # Calculate FPS
        elapsed = time.time() - start_time
        current_fps = 1.0 / elapsed if elapsed > 0 else 0
        fps_list.append(current_fps)
        avg_fps = np.mean(fps_list[-30:])  # Average over last 30 frames
        
        # Add FPS to visualization
        if config.SHOW_FPS:
            combined_frame = visualizer.add_fps(combined_frame, avg_fps)
        
        # Display frame
        combined_frame_rgb = cv2.cvtColor(combined_frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(combined_frame_rgb, use_container_width=True)
        
        # Update statistics
        stats = global_tracker.get_stats()
        stats['Current FPS'] = f"{avg_fps:.1f}"
        stats['Frame'] = frame_count
        stats['Cam1 Tracks'] = len(tracks1)
        stats['Cam2 Tracks'] = len(tracks2)
        
        stats_text = "### 📊 Tracking Statistics\n"
        for key, value in stats.items():
            stats_text += f"**{key}:** {value}  \n"
        
        stats_placeholder.markdown(stats_text)
        status_text.text(f"Processing frame {frame_count}... FPS: {avg_fps:.1f}")
        
        # Limit processing speed for display (optional)
        # time.sleep(0.03)  # ~30 FPS max
    
    return frame_count, np.mean(fps_list) if fps_list else 0


def main():
    """Main Streamlit application"""
    
    # Lazy load modules to avoid import conflicts with Streamlit
    cv2, np, torch, PersonDetector, LocalTracker, ReIDEncoder, GlobalTracker, Visualizer, config = lazy_imports()
    
    st.set_page_config(
        page_title="Multi-Camera Multi-Target Tracking",
        page_icon="🎥",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Title
    st.title("🎥 Multi-Camera Multi-Target Tracking System")
    st.markdown("**Real-time person tracking across multiple camera views with global ID matching**")
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Video file selection
    st.sidebar.subheader("Video Sources")
    
    cam1_file = st.sidebar.file_uploader(
        "Upload Camera 1 Video",
        type=['mp4', 'avi', 'mov'],
        key='cam1'
    )
    
    cam2_file = st.sidebar.file_uploader(
        "Upload Camera 2 Video",
        type=['mp4', 'avi', 'mov'],
        key='cam2'
    )
    
    # Use default paths if no upload
    use_default = st.sidebar.checkbox("Use default video paths", value=True)
    
    # Advanced settings
    st.sidebar.subheader("Advanced Settings")
    
    similarity_threshold = st.sidebar.slider(
        "Similarity Threshold",
        min_value=0.3,
        max_value=0.9,
        value=config.SIMILARITY_THRESHOLD,
        step=0.05,
        help="Minimum cosine similarity for cross-camera matching"
    )
    
    confidence_threshold = st.sidebar.slider(
        "Detection Confidence",
        min_value=0.3,
        max_value=0.9,
        value=config.YOLO_CONF_THRESHOLD,
        step=0.05,
        help="Minimum confidence for person detection"
    )
    
    skip_frames = st.sidebar.slider(
        "Frame Skip (for speed)",
        min_value=1,
        max_value=10,
        value=1,
        step=1,
        help="Process every Nth frame. Higher = faster but less smooth. 1 = all frames, 2 = every other frame, etc."
    )
    
    # Update config
    config.SIMILARITY_THRESHOLD = similarity_threshold
    config.YOLO_CONF_THRESHOLD = confidence_threshold
    
    # Device info
    st.sidebar.subheader("System Information")
    device_info = f"🖥️ **Device:** {config.DEVICE.upper()}"
    if config.DEVICE == 'cuda':
        device_info += f"\n\n✅ GPU: {torch.cuda.get_device_name(0)}"
    st.sidebar.markdown(device_info)
    
    # Main area
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("📹 Live Tracking View")
        frame_placeholder = st.empty()
    
    with col2:
        stats_placeholder = st.empty()
    
    # Control buttons
    st.divider()
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    
    with col_btn1:
        start_button = st.button("▶️ Start Tracking", type="primary", use_container_width=True)
    
    with col_btn2:
        stop_button = st.button("⏹️ Stop", use_container_width=True)
    
    with col_btn3:
        reset_button = st.button("🔄 Reset", use_container_width=True)
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Initialize session state
    if 'tracking_active' not in st.session_state:
        st.session_state.tracking_active = False
    
    if reset_button:
        st.session_state.tracking_active = False
        st.rerun()
    
    if start_button:
        # Determine video paths
        if use_default:
            cam1_path = config.VIDEO_PATHS['cam1']
            cam2_path = config.VIDEO_PATHS['cam2']
            
            if not Path(cam1_path).exists() or not Path(cam2_path).exists():
                st.error("❌ Default video files not found. Please upload videos or place cam1.mp4 and cam2.mp4 in the project directory.")
                return
        else:
            if cam1_file is None or cam2_file is None:
                st.error("❌ Please upload both camera videos.")
                return
            
            # Save uploaded files temporarily
            cam1_path = f"temp_cam1.mp4"
            cam2_path = f"temp_cam2.mp4"
            
            with open(cam1_path, 'wb') as f:
                f.write(cam1_file.read())
            
            with open(cam2_path, 'wb') as f:
                f.write(cam2_file.read())
        
        # Initialize models
        status_text.text("🔄 Initializing models...")
        
        with st.spinner("Loading YOLOv8 detector..."):
            detector = PersonDetector()
        
        with st.spinner("Loading ReID encoder..."):
            reid_encoder = ReIDEncoder()
        
        with st.spinner("Initializing trackers..."):
            tracker1 = LocalTracker(track_buffer=config.TRACK_BUFFER)
            tracker2 = LocalTracker(track_buffer=config.TRACK_BUFFER)
            global_tracker = GlobalTracker()
            visualizer = Visualizer()
        
        # Open video captures
        cap1 = cv2.VideoCapture(cam1_path)
        cap2 = cv2.VideoCapture(cam2_path)
        
        if not cap1.isOpened() or not cap2.isOpened():
            st.error("❌ Failed to open video files.")
            return
        
        status_text.text("✅ All models loaded successfully!")
        time.sleep(1)
        
        # Process videos
        try:
            total_frames, avg_fps = process_video_frames(
                cap1, cap2,
                detector, tracker1, tracker2, reid_encoder,
                global_tracker, visualizer,
                progress_bar, status_text, frame_placeholder, stats_placeholder,
                cv2, np, config,  # Pass modules
                skip_frames=skip_frames  # Pass frame skip setting
            )
            
            status_text.text(f"✅ Processing complete! Processed {total_frames} frames at {avg_fps:.1f} FPS average.")
            progress_bar.progress(1.0)
            
        except Exception as e:
            st.error(f"❌ Error during processing: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
        
        finally:
            cap1.release()
            cap2.release()
            
            # Save gallery state for future sessions
            if 'global_tracker' in locals():
                global_tracker.cleanup()
    
    # Instructions
    if not start_button:
        st.info("""
        ### 📖 Instructions
        
        1. **Upload Videos** - Supports files of **any size** (no 200MB limit!)
        2. **Adjust Settings** in the sidebar:
           - Similarity threshold for cross-camera matching
           - Detection confidence
           - **Frame skip** for faster processing (recommended for large videos)
        3. **Click 'Start Tracking'** to begin processing
        4. **View Results** in real-time with global person IDs across both cameras
        
        ### 🎯 Features
        
        - ✅ YOLOv8 GPU-accelerated person detection
        - ✅ ByteTrack local tracking per camera
        - ✅ ReID feature extraction using OSNet
        - ✅ Hungarian algorithm for cross-camera matching
        - ✅ Global ID persistence and re-entry detection
        - ✅ Real-time visualization with color-coded IDs
        - ✅ **Support for large video files (GB-sized)**
        - ✅ **Frame skipping for faster processing**
        
        ### 🖥️ System Requirements
        
        - NVIDIA GPU with CUDA support (recommended)
        - At least 4GB GPU memory
        - Python 3.10
        
        ### ⚡ Performance Tips
        
        - For **large videos**: Set frame skip to 2-5 for faster processing
        - For **best accuracy**: Set frame skip to 1 (process all frames)
        - Monitor FPS in the stats panel
        """)


if __name__ == "__main__":
    main()
