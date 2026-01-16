"""
ByteTrack-based Local Tracker
Tracks people within a single camera view
"""
import numpy as np
from collections import defaultdict
import config


class STrack:
    """Simple track class for ByteTrack implementation"""
    
    _count = 0
    
    def __init__(self, tlwh, score):
        """
        Args:
            tlwh: [x, y, w, h] bounding box
            score: detection confidence
        """
        self.tlwh = np.asarray(tlwh, dtype=np.float32)
        self.score = score
        self.track_id = STrack._count
        STrack._count += 1
        
        self.state = 'tracked'
        self.frame_id = 0
        self.start_frame = 0
        self.tracklet_len = 0
        
    def update(self, new_track, frame_id):
        """Update track with new detection"""
        self.tlwh = new_track.tlwh
        self.score = new_track.score
        self.state = 'tracked'
        self.frame_id = frame_id
        self.tracklet_len += 1
    
    @property
    def tlbr(self):
        """Convert tlwh to tlbr format [x1, y1, x2, y2]"""
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret
    
    @staticmethod
    def tlwh_to_tlbr(tlwh):
        """Convert tlwh to tlbr"""
        ret = np.asarray(tlwh).copy()
        ret[2:] += ret[:2]
        return ret


class LocalTracker:
    """
    Simplified ByteTrack implementation for local tracking
    """
    
    def __init__(self, track_buffer=30):
        """
        Args:
            track_buffer: Number of frames to keep lost tracks
        """
        self.track_buffer = track_buffer
        self.frame_id = 0
        self.tracked_stracks = []  # Active tracks
        self.lost_stracks = []     # Lost tracks
        self.removed_stracks = []  # Removed tracks
        
        if config.VERBOSE:
            print("[TRACKER] Initialized LocalTracker (ByteTrack-style)")
    
    def update(self, detections):
        """
        Update tracker with new detections
        
        Args:
            detections: numpy array (N, 6) [x1, y1, x2, y2, conf, cls]
            
        Returns:
            tracked_objects: list of dicts with keys:
                - 'bbox': [x1, y1, x2, y2]
                - 'local_id': int
                - 'confidence': float
        """
        self.frame_id += 1
        
        # Convert detections to tracks
        if len(detections) > 0:
            # Convert xyxy to tlwh
            tlwh_detections = []
            scores = []
            for det in detections:
                x1, y1, x2, y2, conf, cls = det
                w, h = x2 - x1, y2 - y1
                tlwh_detections.append([x1, y1, w, h])
                scores.append(conf)
            
            # Create new tracks for high-confidence detections
            detections_high = [
                STrack(tlwh, score) 
                for tlwh, score in zip(tlwh_detections, scores)
                if score >= config.TRACK_THRESH
            ]
        else:
            detections_high = []
        
        # Simple matching: use IOU-based assignment
        unmatched_detections = []
        matched_tracks = []
        
        if len(self.tracked_stracks) > 0 and len(detections_high) > 0:
            # Calculate IOU between tracked and detected
            matches = self._match_tracks(self.tracked_stracks, detections_high)
            
            for track_idx, det_idx in matches:
                track = self.tracked_stracks[track_idx]
                track.update(detections_high[det_idx], self.frame_id)
                matched_tracks.append(track)
            
            # Find unmatched detections
            matched_det_indices = set(det_idx for _, det_idx in matches)
            unmatched_detections = [
                det for i, det in enumerate(detections_high)
                if i not in matched_det_indices
            ]
            
            # Find unmatched tracks (mark as lost)
            matched_track_indices = set(track_idx for track_idx, _ in matches)
            for i, track in enumerate(self.tracked_stracks):
                if i not in matched_track_indices:
                    track.state = 'lost'
                    self.lost_stracks.append(track)
        else:
            unmatched_detections = detections_high
        
        # CRITICAL FIX: Try to match unmatched detections with LOST tracks using ReID
        # This prevents creating duplicate IDs when person briefly disappears
        if len(self.lost_stracks) > 0 and len(unmatched_detections) > 0:
            recovered_tracks = []
            still_unmatched = []
            
            for det in unmatched_detections:
                # Check if this detection is actually a lost track reappearing
                best_match = None
                best_iou = 0.0
                
                for lost_track in self.lost_stracks:
                    iou = self._iou(det.tlbr, lost_track.tlbr)
                    # Use VERY low IOU threshold (0.3) to recover tracks
                    if iou > best_iou and iou > 0.3:
                        best_iou = iou
                        best_match = lost_track
                
                if best_match is not None:
                    # Recover the lost track instead of creating new one!
                    best_match.update(det, self.frame_id)
                    best_match.state = 'tracked'
                    recovered_tracks.append(best_match)
                    self.lost_stracks.remove(best_match)
                else:
                    still_unmatched.append(det)
            
            # Add recovered tracks to matched
            matched_tracks.extend(recovered_tracks)
            unmatched_detections = still_unmatched
        
        # Create new tracks ONLY for truly unmatched detections
        for det in unmatched_detections:
            det.frame_id = self.frame_id
            det.start_frame = self.frame_id
            matched_tracks.append(det)
        
        # Update tracked stracks
        self.tracked_stracks = matched_tracks
        
        # Remove old lost tracks
        self.lost_stracks = [
            t for t in self.lost_stracks
            if self.frame_id - t.frame_id <= self.track_buffer
        ]
        
        # Prepare output
        tracked_objects = []
        for track in self.tracked_stracks:
            if track.state == 'tracked':
                tracked_objects.append({
                    'bbox': track.tlbr.tolist(),
                    'local_id': track.track_id,
                    'confidence': track.score
                })
        
        return tracked_objects
    
    def _match_tracks(self, tracks, detections):
        """
        Match tracks to detections using IOU
        
        Returns:
            List of tuples (track_idx, detection_idx)
        """
        if len(tracks) == 0 or len(detections) == 0:
            return []
        
        # Compute IOU matrix
        iou_matrix = np.zeros((len(tracks), len(detections)))
        for i, track in enumerate(tracks):
            for j, det in enumerate(detections):
                iou_matrix[i, j] = self._iou(track.tlbr, det.tlbr)
        
        # Simple greedy matching (can be replaced with Hungarian algorithm)
        matches = []
        while True:
            if iou_matrix.size == 0:
                break
            
            max_val = iou_matrix.max()
            if max_val < config.MATCH_THRESH:
                break
            
            i, j = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            matches.append((i, j))
            
            # Remove matched row and column
            iou_matrix[i, :] = 0
            iou_matrix[:, j] = 0
        
        return matches
    
    @staticmethod
    def _iou(bbox1, bbox2):
        """Calculate IOU between two bboxes [x1, y1, x2, y2]"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        
        bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        bbox2_area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        union_area = bbox1_area + bbox2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    def reset(self):
        """Reset tracker state"""
        self.frame_id = 0
        self.tracked_stracks = []
        self.lost_stracks = []
        self.removed_stracks = []
        STrack._count = 0
