"""
3D wireframe reconstruction from synthetic training data.
"""
import numpy as np
from typing import List, Tuple
import cv2
from pathlib import Path

from utils import CameraModel, PoseLabel
from edge_detection import EdgeDetector


class WireframeBuilder:
    """Build 3D wireframe model from multi-view synthetic images."""
    
    def __init__(self, camera_model: CameraModel, edge_detector: EdgeDetector):
        """
        Initialize wireframe builder.
        
        Args:
            camera_model: Camera calibration
            edge_detector: Edge detection module
        """
        self.camera = camera_model
        self.edge_detector = edge_detector
    
    def build_from_poses(self, 
                        image_dir: Path,
                        labels: List[PoseLabel],
                        edge_strength_threshold: float = 100.0,
                        max_depth: float = 15.0) -> np.ndarray:
        """
        Build 3D wireframe by back-projecting consistent edge points.
        
        Strategy: For each edge pixel in training images, back-project to 3D ray
        and triangulate across multiple views to get 3D points.
        
        Args:
            image_dir: Directory containing training images
            labels: List of pose labels for training images
            edge_strength_threshold: Minimum gradient magnitude to consider
            max_depth: Maximum depth for back-projection (meters)
            
        Returns:
            Nx3 array of 3D wireframe points in spacecraft body frame
        """
        print(f"Building 3D wireframe from {len(labels)} views...")
        
        wireframe_points = []
        
        # For each training image
        for i, label in enumerate(labels):
            if (i + 1) % 50 == 0:
                print(f"  Processing view {i+1}/{len(labels)}...")
            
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
            
            # Filter by gradient strength
            strong_edges = edges.copy()
            strong_edges[grad_mag < edge_strength_threshold] = 0
            
            # Extract edge points
            edge_coords = np.argwhere(strong_edges > 0)  # [row, col]
            
            if len(edge_coords) == 0:
                continue
            
            # Back-project to 3D using inverse projection
            # We know the pose: spacecraft to camera transform
            # R_cam_to_body = R.T, t_cam_to_body = -R.T @ t
            
            # Sample edge points (limit to avoid too many points)
            if len(edge_coords) > 500:
                indices = np.random.choice(len(edge_coords), 500, replace=False)
                edge_coords = edge_coords[indices]
            
            # Convert to normalized camera coordinates
            u = edge_coords[:, 1]  # x (column)
            v = edge_coords[:, 0]  # y (row)
            
            # Normalize using camera intrinsics
            x_norm = (u - self.camera.cx) / self.camera.fx
            y_norm = (v - self.camera.cy) / self.camera.fy
            
            # Assume depth = distance from camera (use translation magnitude as hint)
            depth_estimate = np.linalg.norm(label.t)
            
            # 3D points in camera frame
            points_cam = np.stack([
                x_norm * depth_estimate,
                y_norm * depth_estimate,
                np.ones_like(x_norm) * depth_estimate
            ], axis=1)
            
            # Transform to body frame
            # P_body = R_cam_to_body @ (P_cam - t_cam_to_body)
            # Since we have R and t from body to camera:
            # R @ P_body + t = P_cam
            # P_body = R.T @ (P_cam - t)
            
            R_cam_to_body = label.R.T
            t_cam_to_body = -label.R.T @ label.t
            
            points_body = (R_cam_to_body @ (points_cam - label.t).T).T
            
            # Filter by reasonable bounds (spacecraft is ~2m diameter)
            valid_mask = np.all(np.abs(points_body) < 3.0, axis=1)
            points_body = points_body[valid_mask]
            
            wireframe_points.append(points_body)
        
        # Concatenate all points
        if len(wireframe_points) == 0:
            print("Warning: No wireframe points generated!")
            return np.empty((0, 3))
        
        wireframe_points = np.vstack(wireframe_points)
        
        print(f"Generated {len(wireframe_points)} raw 3D points")
        
        # Cluster and downsample to get sparse representative points
        wireframe_points = self._cluster_points(wireframe_points, voxel_size=0.05)
        
        print(f"Final wireframe: {len(wireframe_points)} points after clustering")
        
        return wireframe_points
    
    def _cluster_points(self, points: np.ndarray, voxel_size: float = 0.05) -> np.ndarray:
        """
        Cluster 3D points using voxel grid downsampling.
        
        Args:
            points: Nx3 array of 3D points
            voxel_size: Size of voxel grid in meters
            
        Returns:
            Clustered points (one per voxel)
        """
        if len(points) == 0:
            return points
        
        # Compute voxel indices
        voxel_indices = np.floor(points / voxel_size).astype(np.int32)
        
        # Get unique voxels
        unique_voxels, inverse_indices = np.unique(voxel_indices, axis=0, return_inverse=True)
        
        # Average points within each voxel
        clustered_points = []
        for i in range(len(unique_voxels)):
            voxel_mask = inverse_indices == i
            voxel_points = points[voxel_mask]
            centroid = voxel_points.mean(axis=0)
            clustered_points.append(centroid)
        
        return np.array(clustered_points)
    
    def save_wireframe(self, wireframe: np.ndarray, filepath: str):
        """Save wireframe to file."""
        np.save(filepath, wireframe)
        print(f"Saved wireframe to {filepath}")
    
    def load_wireframe(self, filepath: str) -> np.ndarray:
        """Load wireframe from file."""
        wireframe = np.load(filepath)
        print(f"Loaded wireframe with {len(wireframe)} points from {filepath}")
        return wireframe
