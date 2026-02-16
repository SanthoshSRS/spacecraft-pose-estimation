"""
Visualization utilities for pose estimation results.
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional

from utils import CameraModel, PoseLabel


def visualize_edges(image: np.ndarray, edges: np.ndarray, 
                    title: str = "Edge Detection") -> np.ndarray:
    """
    Visualize detected edges overlaid on image.
    
    Args:
        image: Original image
        edges: Binary edge map
        title: Plot title
        
    Returns:
        Visualization image
    """
    # Create RGB visualization
    viz = image.copy()
    if len(viz.shape) == 2:
        viz = cv2.cvtColor(viz, cv2.COLOR_GRAY2BGR)
    
    # Overlay edges in green
    viz[edges > 0] = [0, 255, 0]
    
    return viz


def visualize_pose_projection(image: np.ndarray, 
                              camera: CameraModel,
                              R: np.ndarray, 
                              t: np.ndarray,
                              wireframe_3d: Optional[np.ndarray] = None,
                              title: str = "Pose Projection") -> np.ndarray:
    """
    Visualize estimated pose by projecting 3D wireframe and coordinate frame.
    
    Args:
        image: Original image
        camera: Camera model
        R: 3x3 rotation matrix
        t: 3D translation vector
        wireframe_3d: Optional Nx3 wireframe points to project
        title: Plot title
        
    Returns:
        Visualization image
    """
    viz = image.copy()
    if len(viz.shape) == 2:
        viz = cv2.cvtColor(viz, cv2.COLOR_GRAY2BGR)
    
    # Draw coordinate frame at spacecraft origin
    axis_length = 0.5  # meters
    axes_3d = np.array([
        [0, 0, 0],
        [axis_length, 0, 0],  # X-axis (red)
        [0, axis_length, 0],  # Y-axis (green)
        [0, 0, axis_length]   # Z-axis (blue)
    ])
    
    # Transform to camera frame
    axes_cam = (R @ axes_3d.T).T + t
    
    # Project to 2D
    axes_2d = camera.project_points(axes_cam)
    
    origin = tuple(axes_2d[0].astype(int))
    x_end = tuple(axes_2d[1].astype(int))
    y_end = tuple(axes_2d[2].astype(int))
    z_end = tuple(axes_2d[3].astype(int))
    
    # Draw axes
    cv2.line(viz, origin, x_end, (0, 0, 255), 3)  # X = red
    cv2.line(viz, origin, y_end, (0, 255, 0), 3)  # Y = green
    cv2.line(viz, origin, z_end, (255, 0, 0), 3)  # Z = blue
    
    # Draw wireframe points if available
    if wireframe_3d is not None:
        # Transform to camera frame
        points_cam = (R @ wireframe_3d.T).T + t
        
        # Filter points in front of camera
        valid = points_cam[:, 2] > 0.1
        points_cam = points_cam[valid]
        
        if len(points_cam) > 0:
            # Project to 2D
            points_2d = camera.project_points(points_cam)
            
            # Filter points in image bounds
            in_image = (
                (points_2d[:, 0] >= 0) & (points_2d[:, 0] < camera.width) &
                (points_2d[:, 1] >= 0) & (points_2d[:, 1] < camera.height)
            )
            points_2d = points_2d[in_image]
            
            # Draw points
            for pt in points_2d:
                cv2.circle(viz, tuple(pt.astype(int)), 2, (255, 255, 0), -1)
    
    return viz


def create_comparison_visualization(image: np.ndarray,
                                   camera: CameraModel,
                                   R_est: np.ndarray,
                                   t_est: np.ndarray,
                                   R_gt: np.ndarray,
                                   t_gt: np.ndarray,
                                   wireframe_3d: Optional[np.ndarray] = None,
                                   save_path: Optional[str] = None) -> None:
    """
    Create side-by-side comparison of estimated vs ground truth pose.
    
    Args:
        image: Original image
        camera: Camera model
        R_est: Estimated rotation
        t_est: Estimated translation
        R_gt: Ground truth rotation
        t_gt: Ground truth translation
        wireframe_3d: Optional wireframe points
        save_path: Optional path to save visualization
    """
    # Create visualizations
    viz_est = visualize_pose_projection(image, camera, R_est, t_est, wireframe_3d, "Estimated")
    viz_gt = visualize_pose_projection(image, camera, R_gt, t_gt, wireframe_3d, "Ground Truth")
    
    # Compute error
    from utils import compute_pose_error
    pos_err, ori_err = compute_pose_error(R_est, t_est, R_gt, t_gt)
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    axes[0].imshow(cv2.cvtColor(viz_est, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f'Estimated Pose\nt = [{t_est[0]:.2f}, {t_est[1]:.2f}, {t_est[2]:.2f}]')
    axes[0].axis('off')
    
    axes[1].imshow(cv2.cvtColor(viz_gt, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f'Ground Truth\nt = [{t_gt[0]:.2f}, {t_gt[1]:.2f}, {t_gt[2]:.2f}]')
    axes[1].axis('off')
    
    # Add error info
    fig.suptitle(f'Position Error: {pos_err:.3f}m | Orientation Error: {ori_err:.2f}°', 
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_error_distribution(results_json_path: str, save_path: Optional[str] = None):
    """
    Plot error distribution from results JSON.
    
    Args:
        results_json_path: Path to results JSON file
        save_path: Optional path to save plot
    """
    import json
    
    with open(results_json_path, 'r') as f:
        data = json.load(f)
    
    results = data['results']
    pos_errors = [r['position_error_m'] for r in results]
    ori_errors = [r['orientation_error_deg'] for r in results]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Position error histogram
    axes[0, 0].hist(pos_errors, bins=30, edgecolor='black')
    axes[0, 0].set_xlabel('Position Error (m)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Position Error Distribution')
    axes[0, 0].axvline(np.median(pos_errors), color='r', linestyle='--', 
                       label=f'Median: {np.median(pos_errors):.3f}m')
    axes[0, 0].legend()
    
    # Orientation error histogram
    axes[0, 1].hist(ori_errors, bins=30, edgecolor='black')
    axes[0, 1].set_xlabel('Orientation Error (degrees)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Orientation Error Distribution')
    axes[0, 1].axvline(np.median(ori_errors), color='r', linestyle='--',
                       label=f'Median: {np.median(ori_errors):.2f}°')
    axes[0, 1].legend()
    
    # Scatter plot
    axes[1, 0].scatter(pos_errors, ori_errors, alpha=0.5)
    axes[1, 0].set_xlabel('Position Error (m)')
    axes[1, 0].set_ylabel('Orientation Error (degrees)')
    axes[1, 0].set_title('Position vs Orientation Error')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Success rate curve
    pos_thresholds = np.linspace(0, 1.0, 100)
    ori_threshold = 10  # degrees
    success_rates = []
    
    for thresh in pos_thresholds:
        success = np.sum((np.array(pos_errors) < thresh) & 
                        (np.array(ori_errors) < ori_threshold))
        rate = 100 * success / len(pos_errors)
        success_rates.append(rate)
    
    axes[1, 1].plot(pos_thresholds, success_rates, linewidth=2)
    axes[1, 1].set_xlabel('Position Threshold (m)')
    axes[1, 1].set_ylabel(f'Success Rate (%) @ {ori_threshold}°')
    axes[1, 1].set_title('Success Rate vs Position Threshold')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=50, color='r', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved error distribution plot to {save_path}")
    else:
        plt.show()
    
    plt.close()
