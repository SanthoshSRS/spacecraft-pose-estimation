"""
Pose estimation using ICP and PnP.
"""
import numpy as np
import cv2
from typing import Tuple, Optional
from scipy.spatial import cKDTree

from utils import CameraModel


class PoseEstimator:
    """Pose estimator combining template matching with ICP and PnP refinement."""
    
    def __init__(self, camera_model: CameraModel, wireframe_3d: np.ndarray):
        """
        Initialize pose estimator.
        
        Args:
            camera_model: Camera calibration
            wireframe_3d: Nx3 array of 3D points in spacecraft body frame
        """
        self.camera = camera_model
        self.wireframe_3d = wireframe_3d
        
        # Build KD-tree for 2D edge matching
        if len(wireframe_3d) > 0:
            print(f"Initialized pose estimator with {len(wireframe_3d)} 3D points")
    
    def refine_pose_with_pnp(self,
                            initial_R: np.ndarray,
                            initial_t: np.ndarray,
                            edge_points_2d: np.ndarray,
                            max_iterations: int = 10,
                            reproj_threshold: float = 5.0) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Refine pose estimate using iterative 2D-3D matching and PnP.
        
        Args:
            initial_R: Initial 3x3 rotation matrix
            initial_t: Initial 3D translation vector
            edge_points_2d: Nx2 array of detected 2D edge points
            max_iterations: Maximum ICP iterations
            reproj_threshold: RANSAC reprojection threshold (pixels)
            
        Returns:
            (refined_R, refined_t, n_inliers) tuple
        """
        if len(self.wireframe_3d) == 0 or len(edge_points_2d) == 0:
            return initial_R, initial_t, 0
        
        R_current = initial_R.copy()
        t_current = initial_t.copy()
        
        best_R = R_current.copy()
        best_t = t_current.copy()
        best_inliers = 0
        
        print(f"  Refining pose with {len(edge_points_2d)} 2D edge points...")
        
        for iteration in range(max_iterations):
            # Project 3D wireframe to image using current pose
            # Transform to camera frame: P_cam = R @ P_body + t
            points_3d_cam = (R_current @ self.wireframe_3d.T).T + t_current
            
            # Filter points behind camera
            valid_mask = points_3d_cam[:, 2] > 0.1
            points_3d_cam_valid = points_3d_cam[valid_mask]
            wireframe_3d_valid = self.wireframe_3d[valid_mask]
            
            if len(points_3d_cam_valid) == 0:
                break
            
            # Project to 2D
            points_2d_proj = self.camera.project_points(points_3d_cam_valid)
            
            # Filter points outside image bounds
            in_image = (
                (points_2d_proj[:, 0] >= 0) & (points_2d_proj[:, 0] < self.camera.width) &
                (points_2d_proj[:, 1] >= 0) & (points_2d_proj[:, 1] < self.camera.height)
            )
            points_2d_proj = points_2d_proj[in_image]
            wireframe_3d_valid = wireframe_3d_valid[in_image]
            
            if len(points_2d_proj) < 4:
                break
            
            # Find correspondences: for each 2D edge point, find nearest projected wireframe point
            tree_2d = cKDTree(points_2d_proj)
            distances, indices = tree_2d.query(edge_points_2d, k=1)
            
            # Filter by distance threshold
            correspondence_mask = distances < reproj_threshold * 2
            matched_2d = edge_points_2d[correspondence_mask]
            matched_3d = wireframe_3d_valid[indices[correspondence_mask]]
            
            n_correspondences = len(matched_2d)
            print(f"    Iteration {iteration+1}: {n_correspondences} correspondences")
            
            if n_correspondences < 4:
                break
            
            # Solve PnP with RANSAC
            try:
                # Convert rotation matrix to rodrigues vector
                rvec_init, _ = cv2.Rodrigues(R_current)
                tvec_init = t_current.reshape(3, 1)
                
                success, rvec, tvec, inliers = cv2.solvePnPRansac(
                    matched_3d.astype(np.float32),
                    matched_2d.astype(np.float32),
                    self.camera.K,
                    None,  # No distortion (already undistorted)
                    rvec=rvec_init,
                    tvec=tvec_init,
                    useExtrinsicGuess=True,
                    iterationsCount=100,
                    reprojectionError=reproj_threshold,
                    confidence=0.99,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
                
                if not success or inliers is None:
                    break
                
                n_inliers = len(inliers)
                print(f"    PnP found {n_inliers} inliers")
                
                # Update pose
                R_new, _ = cv2.Rodrigues(rvec)
                t_new = tvec.flatten()
                
                # Keep best solution
                if n_inliers > best_inliers:
                    best_R = R_new
                    best_t = t_new
                    best_inliers = n_inliers
                
                # Check convergence
                pose_change = np.linalg.norm(t_new - t_current)
                if pose_change < 0.01:  # 1cm threshold
                    print(f"    Converged after {iteration+1} iterations")
                    break
                
                R_current = R_new
                t_current = t_new
                
            except cv2.error as e:
                print(f"    PnP failed: {e}")
                break
        
        print(f"  Final: {best_inliers} inliers")
        return best_R, best_t, best_inliers
    
    def estimate_pose_from_templates(self,
                                    template_results: list,
                                    edge_points_2d: np.ndarray,
                                    refine_with_pnp: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Estimate pose from template matching results.
        
        Args:
            template_results: List of (template, distance) from nearest template search
            edge_points_2d: Detected 2D edge points for PnP refinement
            refine_with_pnp: Whether to refine with PnP
            
        Returns:
            (R, t, confidence) tuple
        """
        if len(template_results) == 0:
            # Return identity pose with zero confidence
            return np.eye(3), np.zeros(3), 0.0
        
        # Use best template as initialization
        best_template = template_results[0][0]
        best_distance = template_results[0][1]
        
        initial_R = best_template['pose'].R
        initial_t = best_template['pose'].t
        
        print(f"  Initial pose from template (Chamfer distance: {best_distance:.2f}):")
        print(f"    Translation: {initial_t}")
        
        # Optionally average top-k templates (weighted by inverse distance)
        if len(template_results) > 1:
            # Weight by inverse distance
            weights = []
            Rs = []
            ts = []
            
            for template, dist in template_results[:3]:  # Top 3
                weight = 1.0 / (dist + 1.0)
                weights.append(weight)
                Rs.append(template['pose'].R)
                ts.append(template['pose'].t)
            
            weights = np.array(weights)
            weights /= weights.sum()
            
            # Weighted average of translations
            initial_t = sum(w * t for w, t in zip(weights, ts))
            
            # For rotations, use the best one (averaging rotations is complex)
            initial_R = Rs[0]
        
        # Refine with PnP if requested
        if refine_with_pnp and len(edge_points_2d) > 0:
            refined_R, refined_t, n_inliers = self.refine_pose_with_pnp(
                initial_R, initial_t, edge_points_2d
            )
            
            # Compute confidence based on inliers
            if len(edge_points_2d) > 0:
                confidence = n_inliers / len(edge_points_2d)
            else:
                confidence = 0.0
            
            if n_inliers >= 10:  # Minimum inliers for reliable estimate
                return refined_R, refined_t, confidence
            else:
                print("  Warning: PnP refinement failed, using template pose")
                return initial_R, initial_t, 0.5
        else:
            # Return template pose with moderate confidence
            confidence = 1.0 / (1.0 + best_distance / 10.0)
            return initial_R, initial_t, confidence
