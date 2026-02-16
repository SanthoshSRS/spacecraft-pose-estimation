"""
Utility functions for SPEED+ dataset handling and camera operations.
"""
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import cv2


class CameraModel:
    """Camera model with intrinsics and distortion parameters."""
    
    def __init__(self, camera_json_path: str):
        """Load camera parameters from JSON file."""
        with open(camera_json_path, 'r') as f:
            cam_data = json.load(f)
        
        # Image dimensions
        self.width = cam_data['Nu']
        self.height = cam_data['Nv']
        
        # Camera matrix
        self.K = np.array(cam_data['cameraMatrix'])
        
        # Distortion coefficients [k1, k2, p1, p2, k3]
        self.dist_coeffs = np.array(cam_data['distCoeffs'])
        
        # Focal lengths and principal point
        self.fx = self.K[0, 0]
        self.fy = self.K[1, 1]
        self.cx = self.K[0, 2]
        self.cy = self.K[1, 2]
    
    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """Undistort image using camera parameters."""
        return cv2.undistort(image, self.K, self.dist_coeffs)
    
    def project_points(self, points_3d: np.ndarray) -> np.ndarray:
        """
        Project 3D points to 2D image plane.
        
        Args:
            points_3d: Nx3 array of 3D points in camera frame
            
        Returns:
            Nx2 array of 2D pixel coordinates
        """
        # Handle empty input
        if len(points_3d) == 0:
            return np.empty((0, 2))
        
        # Project using camera matrix
        points_2d_homogeneous = (self.K @ points_3d.T).T
        points_2d = points_2d_homogeneous[:, :2] / points_2d_homogeneous[:, 2:3]
        
        return points_2d


class PoseLabel:
    """Spacecraft pose label with quaternion and translation."""
    
    def __init__(self, filename: str, q_vbs2tango: np.ndarray, r_Vo2To_vbs: np.ndarray):
        """
        Args:
            filename: Image filename
            q_vbs2tango: Quaternion [qx, qy, qz, qw] (scalar last)
            r_Vo2To_vbs: Translation vector [x, y, z]
        """
        self.filename = filename
        self.q = np.array(q_vbs2tango)
        self.t = np.array(r_Vo2To_vbs)
        
        # Convert quaternion to rotation matrix
        self.R = self.quaternion_to_rotation_matrix(self.q)
    
    @staticmethod
    def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
        """
        Convert quaternion to rotation matrix.
        
        Args:
            q: Quaternion [qx, qy, qz, qw] (scalar last)
            
        Returns:
            3x3 rotation matrix
        """
        qx, qy, qz, qw = q
        
        R = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)]
        ])
        
        return R
    
    def get_pose_matrix(self) -> np.ndarray:
        """Get 4x4 transformation matrix [R|t]."""
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T


def load_dataset_labels(json_path: str) -> List[PoseLabel]:
    """
    Load pose labels from SPEED+ JSON file.
    
    Args:
        json_path: Path to train.json or test.json
        
    Returns:
        List of PoseLabel objects
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    labels = []
    for item in data:
        label = PoseLabel(
            filename=item['filename'],
            q_vbs2tango=item['q_vbs2tango_true'],
            r_Vo2To_vbs=item['r_Vo2To_vbs_true']
        )
        labels.append(label)
    
    return labels


def compute_pose_error(R_est: np.ndarray, t_est: np.ndarray, 
                       R_gt: np.ndarray, t_gt: np.ndarray) -> Tuple[float, float]:
    """
    Compute position and orientation errors between estimated and ground truth poses.
    
    Args:
        R_est: Estimated 3x3 rotation matrix
        t_est: Estimated 3D translation vector
        R_gt: Ground truth 3x3 rotation matrix
        t_gt: Ground truth 3D translation vector
        
    Returns:
        (position_error_m, orientation_error_deg) tuple
    """
    # Position error: Euclidean distance
    position_error = np.linalg.norm(t_est - t_gt)
    
    # Orientation error: geodesic distance on SO(3)
    R_error = R_gt.T @ R_est
    trace = np.trace(R_error)
    # Clamp to avoid numerical issues with arccos
    trace = np.clip((trace - 1) / 2, -1.0, 1.0)
    orientation_error_rad = np.arccos(trace)
    orientation_error_deg = np.rad2deg(orientation_error_rad)
    
    return position_error, orientation_error_deg


def sample_uniform_poses(labels: List[PoseLabel], n_samples: int, 
                        random_seed: int = 42) -> List[PoseLabel]:
    """
    Sample poses uniformly from the dataset to cover pose space.
    
    Args:
        labels: List of all pose labels
        n_samples: Number of samples to draw
        random_seed: Random seed for reproducibility
        
    Returns:
        List of sampled PoseLabel objects
    """
    np.random.seed(random_seed)
    
    # For now, simple random sampling
    # TODO: Could implement stratified sampling based on viewing angles
    indices = np.random.choice(len(labels), size=min(n_samples, len(labels)), replace=False)
    
    return [labels[i] for i in indices]
