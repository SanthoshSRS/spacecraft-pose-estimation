# Quick Start Guide

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Quick Commands

### 1. Build Database (First Time Setup)
```bash
cd src
python main.py --build_database
```
⏱ Takes 10-20 minutes | Creates `output/wireframe_3d.npy` and `output/template_database.pkl`

### 2. Run Evaluation
```bash
# Evaluate on 100 lightbox images
python main.py --evaluate --n_test_images 100

# Evaluate on all lightbox images
python main.py --evaluate --n_test_images 0

# Evaluate on sunlamp (harder)
python main.py --evaluate --test_set sunlamp --n_test_images 50
```
⏱ ~2-3 seconds per image

### 3. Single Image Demo
```bash
# Demo on first lightbox image
python demo.py

# Demo on specific image
python demo.py --image lightbox/images/img000005.jpg
```

### 4. All-in-One
```bash
# Build + evaluate in one command
python main.py --build_database --evaluate --n_test_images 50
```

## Configuration Options

### Database Building
```bash
--n_wireframe_views 500   # Number of views for 3D reconstruction
--n_templates 1000        # Number of templates to create
```

### Evaluation
```bash
--test_set lightbox       # or 'sunlamp'
--n_test_images 100       # Number of images (0 = all)
--k_templates 5           # Top-k templates to retrieve
--use_pnp                 # Enable PnP refinement (default)
--no_pnp                  # Disable PnP refinement
```

## Output Files

- `output/wireframe_3d.npy` - 3D wireframe points (binary)
- `output/template_database.pkl` - Template database (binary)
- `output/results_lightbox.json` - Evaluation results (JSON)
- `output/demo_*.png` - Demo visualizations (images)

## Expected Results

| Method | Pos Error | Ori Error | Success@10cm/10° |
|--------|-----------|-----------|------------------|
| Template only | 20-40cm | 15-30° | 10-20% |
| Template+PnP | 15-30cm | 10-25° | 15-35% |

Compare to deep learning: 2-5cm position, 2-5° orientation, 70-90% success rate.

## Troubleshooting

**Error: "Wireframe not found"**
- Run `python main.py --build_database` first

**Error: "Template database not found"**
- Run `python main.py --build_database` first

**Error: "No ground truth found"**
- Check image filename matches test.json entries

**Slow performance**
- Reduce `--n_templates` (e.g., 500 instead of 1000)
- Reduce `--k_templates` (e.g., 3 instead of 5)
- Process fewer images with `--n_test_images`

## Understanding the Pipeline

1. **Edge Detection** - Canny extracts spacecraft edges
2. **Template Matching** - Chamfer distance finds similar poses  
3. **PnP Refinement** - Matches 2D edges to 3D wireframe
4. **Evaluation** - Compares to ground truth

## Key Files

- `main.py` - Main pipeline
- `demo.py` - Single image demo
- `utils.py` - Camera & data utilities
- `edge_detection.py` - Canny edge detector
- `wireframe.py` - 3D reconstruction
- `template_database.py` - Template matching
- `pose_estimation.py` - ICP + PnP

## Tips for Learning

1. Start with demo on single image to see pipeline step-by-step
2. Try template-only (--no_pnp) vs template+PnP to see improvement
3. Compare lightbox (easy) vs sunlamp (hard) test sets
4. Visualize edge detection to understand where it fails
5. Check Chamfer distances - low = good template match

## Next Steps

- Modify edge detection parameters in `edge_detection.py`
- Try different wireframe clustering parameters
- Experiment with template database size
- Compare to deep learning results

For detailed documentation, see README.md
