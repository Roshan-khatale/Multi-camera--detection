"""
YOLOv8-based Person Detector
Detects people in video frames using YOLOv8 on GPU
"""
import torch
import numpy as np
from ultralytics import YOLO
import config


class PersonDetector:
    """
    YOLOv8 person detector for multi-camera tracking
    """
    
    def __init__(self):
        """Initialize YOLOv8 model on GPU"""
        self.model = YOLO(config.YOLO_MODEL)
        self.device = config.DEVICE
        
        # Move model to GPU
        if self.device == 'cuda':
            self.model.to(self.device)
        
        if config.VERBOSE:
            print(f"[DETECTOR] Loaded {config.YOLO_MODEL} on {self.device}")
    
    def detect(self, frame):
        """
        Detect persons in a single frame
        
        Args:
            frame: numpy array (H, W, 3) in BGR format
            
        Returns:
            detections: numpy array of shape (N, 6) with columns:
                        [x1, y1, x2, y2, confidence, class_id]
        """
        # Run inference
        results = self.model(
            frame,
            conf=config.YOLO_CONF_THRESHOLD,
            iou=config.YOLO_IOU_THRESHOLD,
            classes=[config.PERSON_CLASS_ID],  # Only detect persons
            verbose=False,
            device=self.device
        )
        
        # Extract detections
        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            
            for i in range(len(boxes)):
                # Get bounding box coordinates
                xyxy = boxes.xyxy[i].cpu().numpy()  # [x1, y1, x2, y2]
                conf = boxes.conf[i].cpu().item()
                cls = boxes.cls[i].cpu().item()
                
                detections.append([
                    xyxy[0], xyxy[1], xyxy[2], xyxy[3],
                    conf, cls
                ])
        
        return np.array(detections) if detections else np.empty((0, 6))
    
    def detect_batch(self, frames):
        """
        Detect persons in multiple frames (batch processing)
        
        Args:
            frames: list of numpy arrays
            
        Returns:
            list of detection arrays (one per frame)
        """
        results = self.model(
            frames,
            conf=config.YOLO_CONF_THRESHOLD,
            iou=config.YOLO_IOU_THRESHOLD,
            classes=[config.PERSON_CLASS_ID],
            verbose=False,
            device=self.device
        )
        
        all_detections = []
        for result in results:
            detections = []
            if result.boxes is not None:
                boxes = result.boxes
                
                for i in range(len(boxes)):
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    conf = boxes.conf[i].cpu().item()
                    cls = boxes.cls[i].cpu().item()
                    
                    detections.append([
                        xyxy[0], xyxy[1], xyxy[2], xyxy[3],
                        conf, cls
                    ])
            
            all_detections.append(
                np.array(detections) if detections else np.empty((0, 6))
            )
        
        return all_detections
