"""
Visualization utilities for MTMCT system
"""
import cv2
import numpy as np
import config


class Visualizer:
    """
    Handles visualization of tracking results
    """
    
    def __init__(self):
        """Initialize visualizer"""
        self.colors = config.COLORS
        if config.VERBOSE:
            print("[VISUALIZER] Initialized")
    
    def draw_tracks(self, frame, assignments, camera_label="Camera"):
        """
        Draw bounding boxes and labels on frame
        
        Args:
            frame: numpy array (H, W, 3) BGR
            assignments: list of dicts with 'global_id', 'bbox', 'confidence'
            camera_label: Label for this camera view
            
        Returns:
            annotated_frame: Frame with drawings
        """
        annotated = frame.copy()
        
        # Draw camera label
        cv2.putText(
            annotated,
            camera_label,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )
        
        # Draw each track
        for track in assignments:
            global_id = track['global_id']
            bbox = track['bbox']
            confidence = track.get('confidence', 1.0)
            
            # Get color for this global ID
            color = self.colors[global_id % len(self.colors)]
            
            # Draw bounding box
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                config.BBOX_THICKNESS
            )
            
            # Draw label
            label = f"Person #{global_id}"
            label_with_conf = f"{label} ({confidence:.2f})"
            
            # Calculate label size for background
            (label_w, label_h), baseline = cv2.getTextSize(
                label_with_conf,
                cv2.FONT_HERSHEY_SIMPLEX,
                config.FONT_SCALE,
                config.FONT_THICKNESS
            )
            
            # Draw label background
            cv2.rectangle(
                annotated,
                (x1, y1 - label_h - baseline - 5),
                (x1 + label_w, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                annotated,
                label_with_conf,
                (x1, y1 - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                config.FONT_SCALE,
                (255, 255, 255),
                config.FONT_THICKNESS,
                cv2.LINE_AA
            )
        
        return annotated
    
    def stack_frames(self, frames, mode='horizontal'):
        """
        Stack multiple frames horizontally or vertically
        
        Args:
            frames: list of numpy arrays
            mode: 'horizontal' or 'vertical'
            
        Returns:
            stacked_frame: Combined frame
        """
        if len(frames) == 0:
            return None
        
        if len(frames) == 1:
            return frames[0]
        
        # Resize frames to consistent size
        resized = []
        for frame in frames:
            if mode == 'horizontal':
                # Resize to consistent height
                h = config.DISPLAY_HEIGHT
                aspect = frame.shape[1] / frame.shape[0]
                w = int(h * aspect)
                resized_frame = cv2.resize(frame, (w, h))
            else:  # vertical
                # Resize to consistent width
                w = config.DISPLAY_WIDTH
                aspect = frame.shape[0] / frame.shape[1]
                h = int(w * aspect)
                resized_frame = cv2.resize(frame, (w, h))
            
            resized.append(resized_frame)
        
        # Stack frames
        if mode == 'horizontal':
            stacked = np.hstack(resized)
        else:
            stacked = np.vstack(resized)
        
        return stacked
    
    def add_fps(self, frame, fps):
        """
        Add FPS counter to frame
        
        Args:
            frame: numpy array
            fps: float, frames per second
            
        Returns:
            frame with FPS text
        """
        text = f"FPS: {fps:.1f}"
        
        # Position in top-right corner
        (text_w, text_h), baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            config.FONT_SCALE,
            config.FONT_THICKNESS
        )
        
        x = frame.shape[1] - text_w - 10
        y = 30
        
        # Draw background
        cv2.rectangle(
            frame,
            (x - 5, y - text_h - 5),
            (x + text_w + 5, y + baseline + 5),
            (0, 0, 0),
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            config.FONT_SCALE,
            (0, 255, 0),
            config.FONT_THICKNESS,
            cv2.LINE_AA
        )
        
        return frame
    
    def add_stats(self, frame, stats):
        """
        Add tracking statistics to frame
        
        Args:
            frame: numpy array
            stats: dict with statistics
            
        Returns:
            frame with stats
        """
        y_offset = 70
        for key, value in stats.items():
            text = f"{key}: {value}"
            cv2.putText(
                frame,
                text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )
            y_offset += 25
        
        return frame
