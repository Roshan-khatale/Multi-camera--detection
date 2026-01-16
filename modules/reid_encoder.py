"""
ReID Feature Encoder using torchreid
Extracts appearance features for person re-identification
"""
import torch
import torchvision.transforms as T
import numpy as np
import cv2
from PIL import Image
import config
import torchreid


class ReIDEncoder:
    """
    Person Re-Identification feature extractor
    """
    
    def __init__(self):
        """Initialize ReID model on GPU"""
        self.device = torch.device(config.DEVICE)
        
        # Load pre-trained ReID model
        self.model = torchreid.models.build_model(
            name=config.REID_MODEL,
            num_classes=1000,  # Placeholder, we use feature extraction mode
            loss='softmax',
            pretrained=True
        )
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing pipeline
        self.transform = T.Compose([
            T.Resize(config.REID_IMG_SIZE),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        if config.VERBOSE:
            print(f"[REID] Loaded {config.REID_MODEL} on {self.device}")
            print(f"[REID] Feature dimension: {config.REID_FEATURE_DIM}")
    
    def extract_features(self, frame, bboxes):
        """
        Extract ReID features from person crops
        
        Args:
            frame: numpy array (H, W, 3) in BGR format
            bboxes: list of bounding boxes [[x1, y1, x2, y2], ...]
            
        Returns:
            features: numpy array of shape (N, feature_dim)
                     L2-normalized feature vectors
        """
        if len(bboxes) == 0:
            return np.empty((0, config.REID_FEATURE_DIM))
        
        # Crop and preprocess person regions
        crops = []
        for bbox in bboxes:
            x1, y1, x2, y2 = map(int, bbox[:4])
            
            # Ensure bbox is within frame bounds
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                # Invalid bbox, use placeholder
                crops.append(torch.zeros(3, *config.REID_IMG_SIZE))
                continue
            
            # Crop person region
            crop = frame[y1:y2, x1:x2]
            
            # Convert BGR to RGB
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL and apply transforms
            crop_pil = Image.fromarray(crop_rgb)
            crop_tensor = self.transform(crop_pil)
            crops.append(crop_tensor)
        
        # Stack into batch
        batch = torch.stack(crops).to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.model(batch)
        
        # L2 normalization for cosine similarity
        features = torch.nn.functional.normalize(features, p=2, dim=1)
        
        return features.cpu().numpy()
    
    def extract_features_batch(self, frames, bboxes_list):
        """
        Extract features from multiple frames (batch processing)
        
        Args:
            frames: list of numpy arrays
            bboxes_list: list of bbox lists (one per frame)
            
        Returns:
            list of feature arrays (one per frame)
        """
        all_features = []
        
        for frame, bboxes in zip(frames, bboxes_list):
            features = self.extract_features(frame, bboxes)
            all_features.append(features)
        
        return all_features
    
    @staticmethod
    def compute_similarity(features1, features2):
        """
        Compute cosine similarity between two sets of features
        
        Args:
            features1: numpy array (N, D)
            features2: numpy array (M, D)
            
        Returns:
            similarity_matrix: numpy array (N, M)
                              Values in range [0, 1] (cosine similarity)
        """
        if len(features1) == 0 or len(features2) == 0:
            return np.empty((len(features1), len(features2)))
        
        # Cosine similarity = dot product of L2-normalized vectors
        similarity = np.dot(features1, features2.T)
        
        # Clip to [0, 1] for numerical stability
        similarity = np.clip(similarity, 0.0, 1.0)
        
        return similarity
