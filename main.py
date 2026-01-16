"""
Main entry point for Multi-Camera Multi-Target Tracking System
This is a simple command-line version. For the web interface, use: streamlit run app.py
"""
import cv2
import numpy as np
import time
from pathlib import Path

from modules import PersonDetector, LocalTracker, ReIDEncoder, GlobalTracker, Visualizer
import config


def main():
    """Main pipeline for MTMCT system"""
    
    print("="*60)
    print("Multi-Camera Multi-Target Tracking System")
    print("="*60)
    print(f"Device: {config.DEVICE}")
    print(f"YOLOv8 Model: {config.YOLO_MODEL}")
    print(f"ReID Model: {config.REID_MODEL}")
    print(f"Similarity Threshold: {config.SIMILARITY_THRESHOLD}")
    print("="*60)
    
    # Check if video files exist
    cam1_path = config.VIDEO_PATHS['cam1']
    cam2_path = config.VIDEO_PATHS['cam2']
    
    if not Path(cam1_path).exists():
        print(f"ERROR: Camera 1 video not found: {cam1_path}")
        return
    
    if not Path(cam2_path).exists():
        print(f"ERROR: Camera 2 video not found: {cam2_path}")
        return
    
    # Initialize models
    print("\n[1/5] Loading YOLOv8 detector...")
    detector = PersonDetector()
    
    print("[2/5] Loading ReID encoder...")
    reid_encoder = ReIDEncoder()
    
    print("[3/5] Initializing local trackers...")
    tracker1 = LocalTracker(track_buffer=config.TRACK_BUFFER)
    tracker2 = LocalTracker(track_buffer=config.TRACK_BUFFER)
    
    print("[4/5] Initializing global tracker...")
    global_tracker = GlobalTracker()
    
    print("[5/5] Initializing visualizer...")
    visualizer = Visualizer()
    
    print("\n✓ All components initialized successfully!")
    
    # Open video captures
    print(f"\nOpening video streams...")
    cap1 = cv2.VideoCapture(cam1_path)
    cap2 = cv2.VideoCapture(cam2_path)
    
    if not cap1.isOpened():
        print(f"ERROR: Could not open {cam1_path}")
        return
    
    if not cap2.isOpened():
        print(f"ERROR: Could not open {cam2_path}")
        return
    
    # Get video properties
    fps1 = cap1.get(cv2.CAP_PROP_FPS)
    fps2 = cap2.get(cv2.CAP_PROP_FPS)
    total_frames1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Camera 1: {total_frames1} frames @ {fps1:.2f} FPS")
    print(f"Camera 2: {total_frames2} frames @ {fps2:.2f} FPS")
    
    # Processing loop
    print("\n" + "="*60)
    print("Starting processing... Press 'q' to quit")
    print("="*60 + "\n")
    
    frame_count = 0
    fps_list = []
    
    try:
        while True:
            start_time = time.time()
            
            # Read frames
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            
            if not ret1 or not ret2:
                print("\nEnd of video streams reached.")
                break
            
            frame_count += 1
            
            # ===== CAMERA 1 PROCESSING =====
            detections1 = detector.detect(frame1)
            tracks1 = tracker1.update(detections1)
            
            bboxes1 = [t['bbox'] for t in tracks1]
            features1 = reid_encoder.extract_features(frame1, bboxes1) if len(bboxes1) > 0 else np.empty((0, config.REID_FEATURE_DIM))
            
            tracks1_with_features = []
            for i, track in enumerate(tracks1):
                track['feature'] = features1[i] if i < len(features1) else np.zeros(config.REID_FEATURE_DIM)
                tracks1_with_features.append(track)
            
            # ===== CAMERA 2 PROCESSING =====
            detections2 = detector.detect(frame2)
            tracks2 = tracker2.update(detections2)
            
            bboxes2 = [t['bbox'] for t in tracks2]
            features2 = reid_encoder.extract_features(frame2, bboxes2) if len(bboxes2) > 0 else np.empty((0, config.REID_FEATURE_DIM))
            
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
            
            combined_frame = visualizer.stack_frames(
                [frame1_vis, frame2_vis],
                mode=config.STACK_MODE
            )
            
            # Calculate FPS
            elapsed = time.time() - start_time
            current_fps = 1.0 / elapsed if elapsed > 0 else 0
            fps_list.append(current_fps)
            avg_fps = np.mean(fps_list[-30:])
            
            if config.SHOW_FPS:
                combined_frame = visualizer.add_fps(combined_frame, avg_fps)
            
            # Add statistics
            stats = global_tracker.get_stats()
            combined_frame = visualizer.add_stats(combined_frame, {
                'Frame': frame_count,
                'FPS': f"{avg_fps:.1f}",
                'Global IDs': stats['active_global_ids']
            })
            
            # Display
            cv2.imshow('Multi-Camera Tracking', combined_frame)
            
            # Print progress
            if frame_count % 30 == 0:
                print(f"Frame {frame_count}/{min(total_frames1, total_frames2)} | "
                      f"FPS: {avg_fps:.1f} | "
                      f"Cam1: {len(tracks1)} | Cam2: {len(tracks2)} | "
                      f"Global IDs: {stats['active_global_ids']}")
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nUser requested quit.")
                break
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()
        
        print("\n" + "="*60)
        print("Processing Summary")
        print("="*60)
        print(f"Total frames processed: {frame_count}")
        print(f"Average FPS: {np.mean(fps_list):.2f}" if fps_list else "N/A")
        
        stats = global_tracker.get_stats()
        print(f"Total global IDs created: {stats['total_global_ids']}")
        print(f"Active global IDs: {stats['active_global_ids']}")
        print(f"Gallery size: {stats['gallery_size']}")
        print("="*60)


if __name__ == "__main__":
    main()
