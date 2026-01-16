"""
Global Tracker for Multi-Camera Multi-Target Tracking
Production-grade with multi-feature storage and temporal smoothing
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import defaultdict, deque
import pickle
from pathlib import Path
import config


class GlobalTracker:
    """
    Global tracker that matches person identities across multiple cameras
    using appearance features and Hungarian algorithm
    """
    
    def __init__(self):
        """Initialize global tracker with multi-feature storage"""
        self.next_global_id = 1
        self.local_to_global = {}
        
        # Phase 3: Multi-feature gallery (stores multiple features per ID)
        # Structure: {global_id: {'features': deque([...], maxlen=10), 'last_seen': frame_id}}
        self.feature_gallery = {}
        
        # Phase 2: Temporal ID history for smoothing
        self.id_history = {}  # (cam_id, local_id) -> [id1, id2, id3...] last N frames
        
        self.frame_id = 0
        
        # Load persistent gallery if enabled
        if config.ENABLE_PERSISTENT_GALLERY:
            self._load_gallery()
        
        if config.VERBOSE:
            print(f"[GLOBAL_TRACKER] Initialized - {len(self.feature_gallery)} people in gallery")
    
    def update(self, camera_tracks_dict, frame_id=None):
        """
        Update global IDs based on tracks from multiple cameras
        
        Args:
            camera_tracks_dict: Dictionary mapping camera_id to list of tracks
                               Each track: {'local_id': int, 'bbox': [x1,y1,x2,y2], 
                                          'feature': np.array, 'confidence': float}
            frame_id: Current frame number
            
        Returns:
            global_assignments: Dictionary mapping camera_id to list of dicts:
                              {'local_id': int, 'global_id': int, 'bbox': [...]}
        """
        if frame_id is not None:
            self.frame_id = frame_id
        else:
            self.frame_id += 1
        
        # Periodic gallery save (every 100 frames) for persistence
        if config.ENABLE_PERSISTENT_GALLERY and self.frame_id % 100 == 0:
            self._save_gallery()
        
        # Step 1: Match across cameras (if multiple cameras have tracks)
        if len(camera_tracks_dict) >= 2:
            self._match_across_cameras(camera_tracks_dict)
        
        # Step 2: Assign global IDs to all tracks
        global_assignments = self._assign_global_ids(camera_tracks_dict)
        
        # Step 3: Update feature gallery
        self._update_gallery(camera_tracks_dict, global_assignments)
        
        # Step 4: Clean up old entries from gallery
        self._cleanup_gallery()
        
        return global_assignments
    
    def _match_across_cameras(self, camera_tracks_dict):
        """
        Match tracks across different cameras using Hungarian algorithm
        """
        camera_ids = list(camera_tracks_dict.keys())
        
        # For simplicity, match pairs of cameras
        for i in range(len(camera_ids)):
            for j in range(i + 1, len(camera_ids)):
                cam1_id = camera_ids[i]
                cam2_id = camera_ids[j]
                
                cam1_tracks = camera_tracks_dict[cam1_id]
                cam2_tracks = camera_tracks_dict[cam2_id]
                
                if len(cam1_tracks) == 0 or len(cam2_tracks) == 0:
                    continue
                
                # Extract features
                cam1_features = np.array([t['feature'] for t in cam1_tracks])
                cam2_features = np.array([t['feature'] for t in cam2_tracks])
                
                # Compute cosine similarity matrix
                similarity_matrix = np.dot(cam1_features, cam2_features.T)
                
                # Convert similarity to cost (for Hungarian: minimize cost)
                cost_matrix = 1.0 - similarity_matrix
                
                # Apply Hungarian algorithm
                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                
                # Process matches
                for r, c in zip(row_ind, col_ind):
                    similarity = similarity_matrix[r, c]
                    
                    # Only accept match if similarity is above threshold
                    if similarity >= config.SIMILARITY_THRESHOLD:
                        cam1_local_id = cam1_tracks[r]['local_id']
                        cam2_local_id = cam2_tracks[c]['local_id']
                        
                        # Get existing global IDs
                        cam1_key = (cam1_id, cam1_local_id)
                        cam2_key = (cam2_id, cam2_local_id)
                        
                        cam1_global = self.local_to_global.get(cam1_key)
                        cam2_global = self.local_to_global.get(cam2_key)
                        
                        # Merge global IDs
                        if cam1_global is not None and cam2_global is not None:
                            # Both have global IDs, merge them (keep lower ID)
                            if cam1_global != cam2_global:
                                self._merge_global_ids(cam1_global, cam2_global)
                        elif cam1_global is not None:
                            # Assign cam1's global ID to cam2
                            self.local_to_global[cam2_key] = cam1_global
                        elif cam2_global is not None:
                            # Assign cam2's global ID to cam1
                            self.local_to_global[cam1_key] = cam2_global
                        else:
                            # Neither has global ID, create new one
                            new_global_id = self.next_global_id
                            self.next_global_id += 1
                            self.local_to_global[cam1_key] = new_global_id
                            self.local_to_global[cam2_key] = new_global_id
    
    def _assign_global_ids(self, camera_tracks_dict):
        """
        Assign global IDs to all tracks
        Returns assignments for visualization
        """
        global_assignments = defaultdict(list)
        
        for camera_id, tracks in camera_tracks_dict.items():
            for track in tracks:
                local_id = track['local_id']
                key = (camera_id, local_id)
                
                # Check if already has global ID
                if key in self.local_to_global:
                    global_id = self.local_to_global[key]
                else:
                    # AGGRESSIVE GALLERY MATCHING - Try to match with ANY existing person
                    global_id = self._match_with_gallery(track['feature'])
                    
                    # If still no match, check ALL current global IDs in this frame
                    if global_id is None and len(self.feature_gallery) > 0:
                        # Check similarity with ALL existing global IDs
                        best_match_id = None
                        best_similarity = 0.0
                        
                        for existing_gid, gallery_data in self.feature_gallery.items():
                            if len(gallery_data['features']) > 0:
                                avg_feat = np.mean(gallery_data['features'], axis=0)
                                avg_feat = avg_feat / (np.linalg.norm(avg_feat) + 1e-8)
                                sim = np.dot(track['feature'], avg_feat)
                                
                                if sim > best_similarity:
                                    best_similarity = sim
                                    best_match_id = existing_gid
                        
                        # Use existing ID if similarity is good (0.60+)
                        if best_similarity >= 0.60:
                            global_id = best_match_id
                    
                    if global_id is None:
                        # Create new global ID only if truly no match found
                        global_id = self.next_global_id
                        self.next_global_id += 1
                    
                    self.local_to_global[key] = global_id
                
                # Add to assignments
                global_assignments[camera_id].append({
                    'local_id': local_id,
                    'global_id': global_id,
                    'bbox': track['bbox'],
                    'confidence': track.get('confidence', 1.0)
                })
        
        return global_assignments
    
    def _match_with_gallery(self, feature):
        """
        Match feature against gallery using MAXIMUM similarity across all stored features
        Phase 3: Multi-feature matching (research-proven better than average!)
        
        Returns:
            global_id if match found, None otherwise
        """
        if len(self.feature_gallery) == 0:
            return None
        
        best_similarity = 0.0
        best_global_id = None
        
        for global_id, gallery_entry in self.feature_gallery.items():
            gallery_features = list(gallery_entry['features'])
            
            if len(gallery_features) == 0:
                continue
            
            # Phase 3: Use MAXIMUM similarity across all stored features
            if config.USE_MAX_SIMILARITY:
                # Compute similarity with each stored feature
                similarities = [np.dot(feature, stored_feat) for stored_feat in gallery_features]
                
                # Apply temporal decay (recent features weighted higher)
                weights = [config.FEATURE_DECAY_FACTOR ** i for i in range(len(similarities)-1, -1, -1)]
                weighted_sims = [s * w for s, w in zip(similarities, weights)]
                
                # Take maximum weighted self similarity
                similarity = max(weighted_sims) if weighted_sims else 0.0
            else:
                # Fallback: average (not recommended)
                gallery_features_array = np.array(gallery_features)
                avg_feature = np.mean(gallery_features_array, axis=0)
                avg_feature = avg_feature / (np.linalg.norm(avg_feature) + 1e-8)
                similarity = np.dot(feature, avg_feature)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_global_id = global_id
        
        # Lower threshold for re-entry (0.55)
        if best_similarity >= 0.55:
            return best_global_id
        
        return None
    
    def _update_gallery(self, camera_tracks_dict, global_assignments):
        """
        Update feature gallery with current tracks
        Phase 3: Store multiple features (not average!)
        """
        for camera_id, assignments in global_assignments.items():
            tracks = camera_tracks_dict[camera_id]
            track_dict = {t['local_id']: t for t in tracks}
            
            for assignment in assignments:
                global_id = assignment['global_id']
                local_id = assignment['local_id']
                confidence = assignment['confidence']
                
                # Only add high-confidence detections
                if confidence < config.MIN_CONFIDENCE_FOR_GALLERY:
                    continue
                
                track = track_dict[local_id]
                feature = track['feature']
                
                # Initialize gallery entry with deque if needed
                if global_id not in self.feature_gallery:
                    self.feature_gallery[global_id] = {
                        'features': deque(maxlen=config.MAX_FEATURES_PER_ID),
                        'last_seen': self.frame_id
                    }
                
                # Phase 3: Add feature to deque (automatic size limit)
                self.feature_gallery[global_id]['features'].append(feature)
                self.feature_gallery[global_id]['last_seen'] = self.frame_id
    
    def _cleanup_gallery(self):
        """Remove old entries from gallery"""
        to_remove = []
        
        for global_id, entry in self.feature_gallery.items():
            if self.frame_id - entry['last_seen'] > config.REENTRY_WINDOW:
                to_remove.append(global_id)
        
        for global_id in to_remove:
            del self.feature_gallery[global_id]
    
    def _merge_global_ids(self, id1, id2):
        """
        Merge two global IDs (keep the lower one)
        """
        keep_id = min(id1, id2)
        remove_id = max(id1, id2)
        
        # Update all references
        for key, global_id in list(self.local_to_global.items()):
            if global_id == remove_id:
                self.local_to_global[key] = keep_id
        
        # Merge gallery entries
        if remove_id in self.feature_gallery:
            if keep_id in self.feature_gallery:
                # Combine features
                self.feature_gallery[keep_id]['features'].extend(
                    self.feature_gallery[remove_id]['features']
                )
                # Limit size
                if len(self.feature_gallery[keep_id]['features']) > config.GALLERY_MAX_SIZE:
                    self.feature_gallery[keep_id]['features'] = \
                        self.feature_gallery[keep_id]['features'][-config.GALLERY_MAX_SIZE:]
            else:
                self.feature_gallery[keep_id] = self.feature_gallery[remove_id]
            
            del self.feature_gallery[remove_id]
    
    def get_stats(self):
        """Get tracking statistics"""
        return {
            'total_global_ids': self.next_global_id - 1,
            'active_global_ids': len(set(self.local_to_global.values())),
            'gallery_size': len(self.feature_gallery),
            'total_mappings': len(self.local_to_global)
        }
    
    def _load_gallery(self):
        """Load persistent gallery from disk"""
        gallery_path = Path(config.GALLERY_SAVE_PATH)
        
        if gallery_path.exists():
            try:
                with open(gallery_path, 'rb') as f:
                    saved_data = pickle.load(f)
                    self.feature_gallery = saved_data.get('gallery', {})
                    self.next_global_id = saved_data.get('next_id', 1)
                    
                print(f"[GLOBAL_TRACKER] ✅ Loaded {len(self.feature_gallery)} people from persistent gallery")
                print(f"[GLOBAL_TRACKER] Next global ID: {self.next_global_id}")
            except Exception as e:
                print(f"[GLOBAL_TRACKER] Warning: Could not load gallery: {e}")
        else:
            print("[GLOBAL_TRACKER] No persistent gallery found, starting fresh")
    
    def _save_gallery(self):
        """Save gallery to disk for persistent cross-session recognition"""
        if not config.ENABLE_PERSISTENT_GALLERY:
            return
        
        try:
            save_data = {
                'gallery': self.feature_gallery,
                'next_id': self.next_global_id
            }
            
            with open(config.GALLERY_SAVE_PATH, 'wb') as f:
                pickle.dump(save_data, f)
                
            if config.VERBOSE:
                print(f"[GLOBAL_TRACKER] ✅ Saved {len(self.feature_gallery)} people to disk")
        except Exception as e:
            print(f"[GLOBAL_TRACKER] Warning: Could not save gallery: {e}")
    
    def cleanup(self):
        """Save gallery when tracking ends"""
        self._save_gallery()
        print("[GLOBAL_TRACKER] Gallery saved for future sessions!")
