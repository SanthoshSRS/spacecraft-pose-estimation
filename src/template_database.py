"""
Template database for coarse pose estimation.
"""
import numpy as np
import cv2
from typing import List, Dict, Tuple
from pathlib import Path
import pickle

from utils import CameraModel, PoseLabel
from edge_detection import EdgeDetector


class TemplateDatabase:
    """Database of edge templates with associated poses."""
    
    def __init__(self, camera_model: CameraModel, edge_detector: EdgeDetector):
        """
        Initialize template database.
        
        Args:
            camera_model: Camera calibration
            edge_detector: Edge detection module
        """
        self.camera = camera_model
        self.edge_detector = edge_detector
        self.templates = []  # List of (edge_map, pose_label, orientation_histogram)
    
    def build_from_images(self, 
                         image_dir: Path,
                         labels: List[PoseLabel],
                         n_templates: int = 1000) -> None:
        """
        Build template database from training images.
        
        Args:
            image_dir: Directory containing training images
            labels: List of pose labels
            n_templates: Number of templates to create
        """
        print(f"Building template database with {n_templates} entries...")
        
        # Sample labels uniformly
        if len(labels) > n_templates:
            indices = np.linspace(0, len(labels) - 1, n_templates, dtype=int)
            sampled_labels = [labels[i] for i in indices]
        else:
            sampled_labels = labels
        
        self.templates = []
        
        for i, label in enumerate(sampled_labels):
            if (i + 1) % 100 == 0:
                print(f"  Processing template {i+1}/{len(sampled_labels)}...")
            
            # Load image
            img_path = image_dir / label.filename
            if not img_path.exists():
                continue
            
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            
            # Undistort
            image_undist = self.camera.undistort_image(image)
            
            # Detect edges with gradients
            edges, grad_mag, grad_dir = self.edge_detector.detect_edges(
                image_undist, return_gradients=True
            )
            
            # Compute orientation histogram for fast retrieval
            orientation_hist = self.edge_detector.compute_edge_orientation_histogram(
                edges, grad_dir
            )
            
            # Store template
            self.templates.append({
                'edges': edges,
                'pose': label,
                'orientation_hist': orientation_hist
            })
        
        print(f"Created {len(self.templates)} templates")
    
    def find_nearest_templates(self, 
                               query_edges: np.ndarray,
                               query_orientation_hist: np.ndarray,
                               k: int = 5,
                               use_orientation_prefilter: bool = True) -> List[Tuple[Dict, float]]:
        """
        Find k nearest templates to query using Chamfer distance.
        
        Args:
            query_edges: Query edge map
            query_orientation_hist: Query orientation histogram
            k: Number of nearest neighbors to return
            use_orientation_prefilter: If True, pre-filter by orientation similarity
            
        Returns:
            List of (template, distance) tuples, sorted by distance
        """
        if len(self.templates) == 0:
            return []
        
        candidates = self.templates
        
        # Optional: pre-filter by orientation histogram similarity
        if use_orientation_prefilter:
            # Compute histogram distances
            hist_distances = []
            for template in self.templates:
                # Chi-squared distance
                t_hist = template['orientation_hist']
                q_hist = query_orientation_hist
                
                # Avoid division by zero
                epsilon = 1e-10
                chi_sq = np.sum((t_hist - q_hist)**2 / (t_hist + q_hist + epsilon))
                hist_distances.append(chi_sq)
            
            # Keep top 20% by histogram similarity
            n_candidates = max(k * 10, len(self.templates) // 5)
            top_indices = np.argsort(hist_distances)[:n_candidates]
            candidates = [self.templates[i] for i in top_indices]
            print(f"  Pre-filtered to {len(candidates)} candidates using orientation histogram")
        
        # Compute Chamfer distances
        print(f"  Computing Chamfer distances for {len(candidates)} candidates...")
        distances = []
        
        for i, template in enumerate(candidates):
            if (i + 1) % 100 == 0:
                print(f"    {i+1}/{len(candidates)}...")
            
            # Compute bidirectional Chamfer distance
            from edge_detection import compute_bidirectional_chamfer_distance
            dist = compute_bidirectional_chamfer_distance(query_edges, template['edges'])
            distances.append((template, dist))
        
        # Sort by distance and return top k
        distances.sort(key=lambda x: x[1])
        
        return distances[:k]
    
    def save(self, filepath: str):
        """Save template database to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.templates, f)
        print(f"Saved template database to {filepath}")
    
    def load(self, filepath: str):
        """Load template database from file."""
        with open(filepath, 'rb') as f:
            self.templates = pickle.load(f)
        print(f"Loaded template database with {len(self.templates)} templates from {filepath}")
