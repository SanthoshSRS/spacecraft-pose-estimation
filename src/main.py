"""
Main pipeline for classical Canny + PnP spacecraft pose estimation.
"""
import numpy as np
import cv2
from pathlib import Path
import argparse
import json
from tqdm import tqdm

from utils import CameraModel, load_dataset_labels, compute_pose_error, sample_uniform_poses
from edge_detection import EdgeDetector
from wireframe import WireframeBuilder
from template_database import TemplateDatabase
from pose_estimation import PoseEstimator


def build_wireframe_and_templates(args):
    """Build 3D wireframe and template database from synthetic training data."""
    print("="*60)
    print("PHASE 1: Building 3D Wireframe and Template Database")
    print("="*60)
    
    # Load camera model
    camera_json = Path(args.data_dir) / "speedplusv2" / "speedplusv2" / "camera.json"
    camera = CameraModel(str(camera_json))
    print(f"Loaded camera: {camera.width}x{camera.height}, fx={camera.fx:.1f}, fy={camera.fy:.1f}")
    
    # Initialize edge detector
    edge_detector = EdgeDetector(
        gaussian_kernel=5,
        gaussian_sigma=1.0,
        canny_low=50,
        canny_high=150
    )
    
    # Load synthetic training labels
    train_json = Path(args.data_dir) / "speedplusv2" / "speedplusv2" / "synthetic" / "train.json"
    print(f"\nLoading training labels from {train_json}...")
    train_labels = load_dataset_labels(str(train_json))
    print(f"Loaded {len(train_labels)} training labels")
    
    # Sample poses for wireframe building
    print(f"\n1. Building 3D wireframe from {args.n_wireframe_views} views...")
    wireframe_samples = sample_uniform_poses(train_labels, args.n_wireframe_views)
    
    wireframe_builder = WireframeBuilder(camera, edge_detector)
    image_dir = Path(args.data_dir) / "speedplusv2" / "speedplusv2" / "synthetic" / "images"
    
    wireframe_3d = wireframe_builder.build_from_poses(
        image_dir=image_dir,
        labels=wireframe_samples,
        edge_strength_threshold=80.0
    )
    
    # Save wireframe
    wireframe_path = Path(args.output_dir) / "wireframe_3d.npy"
    wireframe_path.parent.mkdir(parents=True, exist_ok=True)
    wireframe_builder.save_wireframe(wireframe_3d, str(wireframe_path))
    
    # Build template database
    print(f"\n2. Building template database with {args.n_templates} templates...")
    template_db = TemplateDatabase(camera, edge_detector)
    template_db.build_from_images(
        image_dir=image_dir,
        labels=train_labels,
        n_templates=args.n_templates
    )
    
    # Save template database
    template_path = Path(args.output_dir) / "template_database.pkl"
    template_db.save(str(template_path))
    
    print("\n✓ Wireframe and template database built successfully!")


def evaluate_on_test_set(args):
    """Evaluate pose estimation on test set."""
    print("="*60)
    print("PHASE 2: Evaluating on Test Set")
    print("="*60)
    
    # Load camera model
    camera_json = Path(args.data_dir) / "speedplusv2" / "speedplusv2" / "camera.json"
    camera = CameraModel(str(camera_json))
    
    # Initialize edge detector
    edge_detector = EdgeDetector(
        gaussian_kernel=5,
        gaussian_sigma=1.0,
        canny_low=50,
        canny_high=150
    )
    
    # Load wireframe
    wireframe_path = Path(args.output_dir) / "wireframe_3d.npy"
    if not wireframe_path.exists():
        print(f"Error: Wireframe not found at {wireframe_path}")
        print("Please run with --build_database first")
        return
    
    wireframe_3d = np.load(str(wireframe_path))
    print(f"Loaded wireframe with {len(wireframe_3d)} 3D points")
    
    # Load template database
    template_path = Path(args.output_dir) / "template_database.pkl"
    if not template_path.exists():
        print(f"Error: Template database not found at {template_path}")
        print("Please run with --build_database first")
        return
    
    template_db = TemplateDatabase(camera, edge_detector)
    template_db.load(str(template_path))
    
    # Initialize pose estimator
    pose_estimator = PoseEstimator(camera, wireframe_3d)
    
    # Load test labels
    test_json = Path(args.data_dir) / "speedplusv2" / "speedplusv2" / args.test_set / "test.json"
    print(f"\nLoading test labels from {test_json}...")
    test_labels = load_dataset_labels(str(test_json))
    print(f"Loaded {len(test_labels)} test images")
    
    # Limit to first N for faster testing
    if args.n_test_images > 0:
        test_labels = test_labels[:args.n_test_images]
        print(f"Evaluating on first {len(test_labels)} images")
    
    # Evaluate
    image_dir = Path(args.data_dir) / "speedplusv2" / "speedplusv2" / args.test_set / "images"
    
    results = []
    errors_position = []
    errors_orientation = []
    
    print("\nProcessing test images...")
    for i, label in enumerate(tqdm(test_labels)):
        # Load image
        img_path = image_dir / label.filename
        if not img_path.exists():
            continue
        
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        
        print(f"\n[{i+1}/{len(test_labels)}] Processing {label.filename}")
        
        # Undistort
        image_undist = camera.undistort_image(image)
        
        # Detect edges
        edges, grad_mag, grad_dir = edge_detector.detect_edges(image_undist, return_gradients=True)
        edge_points_2d = edge_detector.extract_edge_points(edges)
        orientation_hist = edge_detector.compute_edge_orientation_histogram(edges, grad_dir)
        
        print(f"  Detected {len(edge_points_2d)} edge points")
        
        # Find nearest templates
        template_results = template_db.find_nearest_templates(
            edges, orientation_hist, k=args.k_templates
        )
        
        if len(template_results) == 0:
            print("  Warning: No templates found!")
            continue
        
        # Estimate pose
        R_est, t_est, confidence = pose_estimator.estimate_pose_from_templates(
            template_results, edge_points_2d, refine_with_pnp=args.use_pnp
        )
        
        # Compute error
        pos_err, ori_err = compute_pose_error(R_est, t_est, label.R, label.t)
        
        print(f"  Estimated pose - Translation: {t_est}")
        print(f"  Ground truth   - Translation: {label.t}")
        print(f"  Position error: {pos_err:.3f} m")
        print(f"  Orientation error: {ori_err:.2f}°")
        print(f"  Confidence: {confidence:.3f}")
        
        errors_position.append(pos_err)
        errors_orientation.append(ori_err)
        
        results.append({
            'filename': label.filename,
            'position_error_m': float(pos_err),
            'orientation_error_deg': float(ori_err),
            'confidence': float(confidence),
            'R_est': R_est.tolist(),
            't_est': t_est.tolist()
        })
    
    # Compute statistics
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    errors_position = np.array(errors_position)
    errors_orientation = np.array(errors_orientation)
    
    print(f"\nPosition Error (meters):")
    print(f"  Mean:   {errors_position.mean():.4f}")
    print(f"  Median: {np.median(errors_position):.4f}")
    print(f"  Std:    {errors_position.std():.4f}")
    print(f"  Min:    {errors_position.min():.4f}")
    print(f"  Max:    {errors_position.max():.4f}")
    
    print(f"\nOrientation Error (degrees):")
    print(f"  Mean:   {errors_orientation.mean():.2f}")
    print(f"  Median: {np.median(errors_orientation):.2f}")
    print(f"  Std:    {errors_orientation.std():.2f}")
    print(f"  Min:    {errors_orientation.min():.2f}")
    print(f"  Max:    {errors_orientation.max():.2f}")
    
    # Success rates
    thresholds = [(0.1, 10), (0.05, 5), (0.02, 2)]
    print(f"\nSuccess Rates:")
    for pos_thresh, ori_thresh in thresholds:
        success = np.sum((errors_position < pos_thresh) & (errors_orientation < ori_thresh))
        rate = 100 * success / len(errors_position)
        print(f"  @ {pos_thresh*100:.0f}cm & {ori_thresh}°: {rate:.1f}% ({success}/{len(errors_position)})")
    
    # Save results
    results_path = Path(args.output_dir) / f"results_{args.test_set}.json"
    with open(results_path, 'w') as f:
        json.dump({
            'config': vars(args),
            'statistics': {
                'position_error_mean': float(errors_position.mean()),
                'position_error_median': float(np.median(errors_position)),
                'orientation_error_mean': float(errors_orientation.mean()),
                'orientation_error_median': float(np.median(errors_orientation)),
                'n_images': len(errors_position)
            },
            'results': results
        }, f, indent=2)
    
    print(f"\nResults saved to {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Classical Canny + PnP Pose Estimation for SPEED+")
    
    parser.add_argument('--data_dir', type=str, 
                       default=r'C:\Users\santh\Next Generation Spacecraft Pose Estimation Dataset (SPEED+)',
                       help='Path to SPEED+ dataset root')
    
    parser.add_argument('--output_dir', type=str, default='./output',
                       help='Directory for outputs (wireframe, templates, results)')
    
    parser.add_argument('--build_database', action='store_true',
                       help='Build wireframe and template database')
    
    parser.add_argument('--evaluate', action='store_true',
                       help='Evaluate on test set')
    
    parser.add_argument('--test_set', type=str, default='lightbox',
                       choices=['lightbox', 'sunlamp'],
                       help='Test set to evaluate on')
    
    parser.add_argument('--n_wireframe_views', type=int, default=500,
                       help='Number of views for wireframe construction')
    
    parser.add_argument('--n_templates', type=int, default=1000,
                       help='Number of templates in database')
    
    parser.add_argument('--k_templates', type=int, default=5,
                       help='Number of nearest templates to retrieve')
    
    parser.add_argument('--n_test_images', type=int, default=100,
                       help='Number of test images to evaluate (0 = all)')
    
    parser.add_argument('--use_pnp', action='store_true', default=True,
                       help='Use PnP refinement (default: enabled)')
    
    parser.add_argument('--no_pnp', dest='use_pnp', action='store_false',
                       help='Disable PnP refinement')
    
    args = parser.parse_args()
    
    print("Classical Canny + PnP Pose Estimation")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Test set: {args.test_set}")
    print(f"PnP refinement: {'enabled' if args.use_pnp else 'disabled'}")
    print("=" * 60)
    
    if args.build_database:
        build_wireframe_and_templates(args)
    
    if args.evaluate:
        evaluate_on_test_set(args)
    
    if not args.build_database and not args.evaluate:
        print("\nNo action specified. Use --build_database and/or --evaluate")
        parser.print_help()


if __name__ == '__main__':
    main()
