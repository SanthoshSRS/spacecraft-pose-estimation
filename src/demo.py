"""
Quick demo script showing pose estimation on a single test image.
"""
import sys
from pathlib import Path
import cv2
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from utils import CameraModel, load_dataset_labels
from edge_detection import EdgeDetector
from template_database import TemplateDatabase
from pose_estimation import PoseEstimator
from visualization import create_comparison_visualization


def demo_single_image(image_path: str, 
                     wireframe_path: str = "./output/wireframe_3d.npy",
                     template_path: str = "./output/template_database.pkl",
                     data_dir: str = r"C:\Users\santh\Next Generation Spacecraft Pose Estimation Dataset (SPEED+)"):
    """
    Run pose estimation on a single image and visualize results.
    
    Args:
        image_path: Path to test image (e.g., "lightbox/images/img000001.jpg")
        wireframe_path: Path to saved wireframe
        template_path: Path to saved template database
        data_dir: Root directory of SPEED+ dataset
    """
    print("="*60)
    print("Demo: Single Image Pose Estimation")
    print("="*60)
    
    # Setup paths
    data_root = Path(data_dir) / "speedplusv2" / "speedplusv2"
    camera_json = data_root / "camera.json"
    
    # Determine test set from image path
    if "lightbox" in image_path:
        test_set = "lightbox"
    elif "sunlamp" in image_path:
        test_set = "sunlamp"
    else:
        print("Error: Cannot determine test set from image path")
        return
    
    test_json = data_root / test_set / "test.json"
    image_filename = Path(image_path).name
    
    # Load camera
    print(f"\n1. Loading camera model...")
    camera = CameraModel(str(camera_json))
    
    # Load ground truth label
    print(f"2. Loading ground truth from {test_json}...")
    labels = load_dataset_labels(str(test_json))
    label = next((l for l in labels if l.filename == image_filename), None)
    
    if label is None:
        print(f"Error: No ground truth found for {image_filename}")
        return
    
    print(f"   Ground truth translation: {label.t}")
    
    # Initialize edge detector
    print(f"3. Initializing edge detector...")
    edge_detector = EdgeDetector(
        gaussian_kernel=5,
        gaussian_sigma=1.0,
        canny_low=50,
        canny_high=150
    )
    
    # Load wireframe
    print(f"4. Loading 3D wireframe from {wireframe_path}...")
    if not Path(wireframe_path).exists():
        print(f"Error: Wireframe not found. Run with --build_database first.")
        return
    
    wireframe_3d = np.load(wireframe_path)
    print(f"   Loaded {len(wireframe_3d)} 3D points")
    
    # Load template database
    print(f"5. Loading template database from {template_path}...")
    if not Path(template_path).exists():
        print(f"Error: Template database not found. Run with --build_database first.")
        return
    
    template_db = TemplateDatabase(camera, edge_detector)
    template_db.load(template_path)
    
    # Initialize pose estimator
    print(f"6. Initializing pose estimator...")
    pose_estimator = PoseEstimator(camera, wireframe_3d)
    
    # Load and process image
    full_image_path = data_root / test_set / "images" / image_filename
    print(f"7. Processing image: {full_image_path}...")
    
    image = cv2.imread(str(full_image_path))
    if image is None:
        print(f"Error: Could not load image from {full_image_path}")
        return
    
    # Undistort
    image_undist = camera.undistort_image(image)
    
    # Detect edges
    print(f"8. Detecting edges...")
    edges, grad_mag, grad_dir = edge_detector.detect_edges(image_undist, return_gradients=True)
    edge_points_2d = edge_detector.extract_edge_points(edges)
    orientation_hist = edge_detector.compute_edge_orientation_histogram(edges, grad_dir)
    
    print(f"   Detected {len(edge_points_2d)} edge points")
    
    # Find nearest templates
    print(f"9. Searching for nearest templates...")
    template_results = template_db.find_nearest_templates(
        edges, orientation_hist, k=5
    )
    
    if len(template_results) == 0:
        print("Error: No templates found!")
        return
    
    print(f"   Found {len(template_results)} nearest templates")
    for i, (template, dist) in enumerate(template_results):
        print(f"     #{i+1}: Chamfer distance = {dist:.2f}")
    
    # Estimate pose
    print(f"10. Estimating pose with PnP refinement...")
    R_est, t_est, confidence = pose_estimator.estimate_pose_from_templates(
        template_results, edge_points_2d, refine_with_pnp=True
    )
    
    # Compute error
    from utils import compute_pose_error
    pos_err, ori_err = compute_pose_error(R_est, t_est, label.R, label.t)
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"\nEstimated pose:")
    print(f"  Translation: [{t_est[0]:.4f}, {t_est[1]:.4f}, {t_est[2]:.4f}]")
    print(f"\nGround truth:")
    print(f"  Translation: [{label.t[0]:.4f}, {label.t[1]:.4f}, {label.t[2]:.4f}]")
    print(f"\nErrors:")
    print(f"  Position:    {pos_err:.4f} m")
    print(f"  Orientation: {ori_err:.2f}°")
    print(f"  Confidence:  {confidence:.3f}")
    
    # Visualize
    print(f"\n11. Creating visualization...")
    output_dir = Path("./output")
    output_dir.mkdir(exist_ok=True)
    
    viz_path = output_dir / f"demo_{image_filename}"
    create_comparison_visualization(
        image_undist, camera, R_est, t_est, label.R, label.t,
        wireframe_3d, save_path=str(viz_path)
    )
    
    print(f"\n✓ Demo complete! Visualization saved to {viz_path}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Demo: Pose estimation on single image")
    parser.add_argument('--image', type=str, default='lightbox/images/img000001.jpg',
                       help='Path to test image (relative to dataset root)')
    parser.add_argument('--wireframe', type=str, default='./output/wireframe_3d.npy',
                       help='Path to wireframe file')
    parser.add_argument('--templates', type=str, default='./output/template_database.pkl',
                       help='Path to template database')
    parser.add_argument('--data_dir', type=str,
                       default=r'C:\Users\santh\Next Generation Spacecraft Pose Estimation Dataset (SPEED+)',
                       help='Root directory of SPEED+ dataset')
    
    args = parser.parse_args()
    
    demo_single_image(args.image, args.wireframe, args.templates, args.data_dir)
