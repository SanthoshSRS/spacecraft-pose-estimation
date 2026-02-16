# Classical Canny + PnP Pose Estimation for SPEED+

A classical computer vision implementation of spacecraft pose estimation using Canny edge detection and Perspective-n-Point (PnP) algorithms. This is a **learning exercise** to understand why classical methods struggle on modern benchmarks compared to deep learning approaches.

## Overview

This implementation combines:
1. **Canny Edge Detection** - Extracts edges from spacecraft images
2. **Template Matching** - Finds nearest poses using Chamfer distance
3. **3D Wireframe Reconstruction** - Builds pseudo-CAD model from synthetic data
4. **ICP + PnP Refinement** - Refines pose using 2D-3D correspondences

## Architecture

```
src/
├── main.py                 # Main pipeline
├── utils.py                # Camera model and data loading
├── edge_detection.py       # Canny edge detector and Chamfer distance
├── wireframe.py            # 3D wireframe reconstruction
├── template_database.py    # Template database for coarse estimation
├── pose_estimation.py      # ICP and PnP pose refinement
└── visualization.py        # Result visualization
```

## Dataset Structure

Expected SPEED+ dataset structure:
```
speedplusv2/
├── camera.json                   # Camera intrinsics
├── synthetic/
│   ├── train.json               # Training labels (10k+ images)
│   └── images/
├── lightbox/
│   ├── test.json                # Test labels (controlled lighting)
│   └── images/
└── sunlamp/
    ├── test.json                # Test labels (harsh lighting)
    └── images/
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Build Wireframe and Template Database

This processes synthetic training data to create:
- **3D Wireframe**: Sparse 3D point cloud representing spacecraft edges
- **Template Database**: Edge maps with associated poses for matching

```bash
cd src
python main.py --build_database --n_wireframe_views 500 --n_templates 1000
```

Parameters:
- `--n_wireframe_views`: Number of synthetic views for 3D reconstruction (default: 500)
- `--n_templates`: Number of templates to store (default: 1000)

This will create:
- `output/wireframe_3d.npy` - 3D wireframe points
- `output/template_database.pkl` - Template database

**⏱ Expected time:** 10-20 minutes on CPU

### Step 2: Evaluate on Test Set

Run pose estimation on lightbox test images:

```bash
python main.py --evaluate --test_set lightbox --n_test_images 100
```

Parameters:
- `--test_set`: Choose `lightbox` or `sunlamp` (default: lightbox)
- `--n_test_images`: Number of images to evaluate (0 = all, default: 100)
- `--k_templates`: Number of nearest templates to retrieve (default: 5)
- `--use_pnp` / `--no_pnp`: Enable/disable PnP refinement

Results saved to: `output/results_lightbox.json`

**⏱ Expected time:** ~2-3 seconds per image

### Combined Run

```bash
python main.py --build_database --evaluate --n_test_images 50
```

## Algorithm Pipeline

### Phase 1: Offline Preparation

1. **Sample Training Views**
   - Select 500 diverse synthetic images uniformly across pose space

2. **Build 3D Wireframe**
   - For each view: detect edges → back-project to 3D using ground truth pose
   - Cluster 3D points using voxel grid (5cm resolution)
   - Result: ~1000-5000 3D wireframe points

3. **Create Template Database**
   - Sample 1000 synthetic images
   - Compute Canny edges + orientation histograms
   - Store edge maps with poses

### Phase 2: Online Pose Estimation

For each test image:

1. **Preprocessing**
   - Undistort image using camera parameters
   - Apply Gaussian blur (σ=1.0)
   - Canny edge detection (thresholds: 50, 150)

2. **Coarse Pose Estimation**
   - Pre-filter templates by orientation histogram similarity
   - Compute bidirectional Chamfer distance to remaining templates
   - Return top-5 nearest matches

3. **Fine Pose Refinement (Optional)**
   - Initialize with best template pose
   - Iterative ICP:
     - Project 3D wireframe to image
     - Match 2D detected edges to projected points
     - Solve PnP with RANSAC
     - Iterate until convergence (max 10 iterations)

4. **Validation**
   - Compute position error: ||t_est - t_gt||
   - Compute orientation error: geodesic distance on SO(3)

## Expected Performance

Based on the research and implementation:

| Method | Position Error | Orientation Error | Success @ 10cm/10° |
|--------|---------------|-------------------|-------------------|
| Template only | 20-40 cm | 15-30° | 10-20% |
| Template + PnP | 15-30 cm | 10-25° | 15-35% |
| Deep Learning (SPEED+ winners) | 2-5 cm | 2-5° | 70-90% |

**Why Classical Methods Struggle:**
1. **No 3D Model** - SPEED+ provides no CAD model or keypoint annotations
2. **Synthetic-to-Real Gap** - Template edges differ from real images
3. **Lighting Variation** - Edge strength varies significantly
4. **Symmetry Ambiguity** - Spacecraft has rotational symmetries
5. **Computational Cost** - Template matching doesn't scale well

## Key Learning Points

This implementation demonstrates:

✅ **Edge detection fundamentals** - Canny algorithm with hysteresis thresholding
✅ **Template matching** - Chamfer distance for 2D shape comparison  
✅ **Structure from Motion** - Back-projecting 2D to 3D with known poses
✅ **PnP solvers** - EPnP with RANSAC for robust pose estimation
✅ **ICP algorithm** - Iterative closest point for correspondence refinement

❌ **Why it underperforms:**
- Classical methods lack learned features robust to appearance variation
- Template discretization loses continuous pose space coverage
- Edge detection is brittle to lighting and texture
- No learned priors about spacecraft geometry

## Evaluation Metrics

- **Position Error**: Euclidean distance between estimated and ground truth translation (meters)
- **Orientation Error**: Geodesic distance on SO(3) using trace of rotation error matrix (degrees)
- **Success Rate**: Percentage of estimates within threshold (e.g., 10cm position AND 10° orientation)

## Visualization

Results include:
- Per-image errors and confidence scores
- Statistical summary (mean, median, std)
- Success rates at multiple thresholds
- JSON output for further analysis

To visualize specific results:

```python
from visualization import create_comparison_visualization, plot_error_distribution

# Plot error distributions
plot_error_distribution('output/results_lightbox.json', 'output/error_plot.png')
```

## Limitations & Future Work

**Current Limitations:**
- No multi-view triangulation (uses single-view back-projection)
- Simple voxel clustering (could use DBSCAN or plane fitting)
- Orientation histogram pre-filtering is basic
- No learned edge detection (HED/BDCN would be better)

**Potential Improvements:**
- Hybrid approach: learned edge detector + classical PnP
- Better template sampling using viewing sphere discretization
- Domain adaptation techniques for syn-to-real gap
- Contour-based matching (Generalized Hough Transform)

## References

- SPEED+ Dataset: https://zenodo.org/record/5588480
- Canny Edge Detection: Canny (1986)
- EPnP: Lepetit et al. (2009)
- Chamfer Distance: Barrow et al. (1977)

## License

This is educational code for learning classical computer vision. SPEED+ dataset has its own license (see LICENSE.md in dataset).
