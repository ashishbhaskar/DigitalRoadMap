# Lane-Level Map Reconstruction - Arman et al. (2021) Implementation

This repository contains a high-fidelity implementation of the lane-level map reconstruction algorithm described in:

**"Lane-level routable digital map reconstruction for motorway networks using low-precision GPS data"** by Arman et al. (2021)

## Overview

The implementation faithfully replicates the paper's three-step methodology:

1. **Network Segmentation** - Uses QuickBundles clustering and incidence analysis to detect merge/diverge nodes
2. **Centerline Construction** - Applies Fréchet distance analysis with custom smoothing algorithm
3. **Lane Identification** - Employs constrained GMM with iterative centerline correction

## Key Features

### ✅ Complete Paper Implementation
- **QuickBundles clustering** for trajectory bundling (Step 1)
- **Incidence analysis** with f_Q thresholds (3.5% diverge, 2.7% merge)
- **Pseudo Code 1 smoother** for centerline refinement (Step 2)
- **Two-stage outlier removal** (distribution-based + LOF)
- **Constrained GMM** with std dev limits (0.90-1.02m)
- **Iterative centerline correction** (1cm convergence threshold)
- **Kolmogorov-Smirnov validation** for normality testing

### 🛡️ Robust Implementation
- Fallback clustering when DiPy unavailable
- Error handling and validation at each step
- Configurable parameters for different scenarios
- Comprehensive logging and progress tracking

## Installation

```bash
# Clone or navigate to the repository
cd QUTPaper/Baselines/arman

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- `pandas` - Data manipulation
- `geopandas` - Geospatial data handling
- `scikit-learn` - Machine learning algorithms
- `numpy` - Numerical computations
- `matplotlib` - Visualization
- `shapely` - Geometric operations
- `frechetdist` - Fréchet distance calculation
- `pyproj` - Coordinate transformations
- `dipy` - QuickBundles clustering (optional)
- `scipy` - Statistical functions

## Usage

### Basic Usage

```python
from data_loader import load_geolife_data
from step1_network_segmentation import detect_nodes_and_segment
from step2_centerline_construction import construct_centerline
from step3_lane_identification import identify_lanes
from utils import project_to_utm, plot_results

# Load trajectory data
trajectories_gdf = load_geolife_data('./data/Data', bbox=(116.3, 39.9, 116.5, 40.1))

# Project to UTM for accurate distance calculations
trajectories_gdf, utm_crs = project_to_utm(trajectories_gdf)

# Step 1: Network Segmentation
segments = detect_nodes_and_segment(trajectories_gdf)

# Step 2: Centerline Construction
centerline = construct_centerline(segments[0])

# Step 3: Lane Identification
points_gdf = convert_trajectories_to_points(segments[0])
lanes_gdf, boundaries = identify_lanes(points_gdf, centerline)

# Visualization
plot_results(segments[0], centerline, lanes_gdf, boundaries, 'output.png')
```

### Testing with Synthetic Data

```bash
# Run comprehensive test with synthetic data
python test_implementation.py
```

This creates synthetic 3-lane highway trajectories and validates the complete pipeline.

## Algorithm Details

### Step 1: Network Segmentation

**QuickBundles Clustering:**
- Groups trajectories into bundles using streamline clustering
- Threshold: 20.0 meters (configurable)
- Minimum bundle size: 3 trajectories

**Incidence Analysis:**
- Calculates intersection rate between trajectory bundles
- Detects nodes where incidence rate changes significantly
- Uses paper's calibrated thresholds (f_Q = 0.035, f_Q' = 0.027)

**Precise Segmentation:**
- Splits trajectories at detected nodes with 30m buffer
- Removes segments shorter than buffer distance

### Step 2: Centerline Construction

**Fréchet Distance Matrix:**
- Computes pairwise distances between all trajectories
- Normalizes to dissimilarity scores (S_FD)
- Removes outliers using z-score threshold (1.96)

**Dissimilar Pair Selection:**
- Selects pairs with S_FD > 0.60 (S* threshold)
- Ensures no trajectory appears in multiple pairs

**Midpoint Calculation:**
- Samples midpoints at 10m intervals along trajectories
- Averages midpoints at each longitudinal distance

**Smoother Algorithm (Pseudo Code 1):**
- Iteratively eliminates zig-zag patterns
- Calculates headings between consecutive points
- Adjusts positions where heading signs indicate unnatural turns
- Converges when max adjustment < 1e-5

### Step 3: Lane Identification

**Two-Stage Outlier Removal:**
1. **Distribution-based filter:** Removes wrong-side-of-road points
2. **LOF with elbow method:** Applies Local Outlier Factor to remaining data

**Constrained GMM:**
- Custom EM algorithm implementation
- Enforces zero covariance between clusters
- Clips standard deviation to [0.90, 1.02] meter range
- Tests C-1, C, and C+1 cluster configurations

**Iterative Centerline Correction:**
- Recalculates true centerline based on lane means
- Repeats lane identification with corrected centerline
- Continues until centerline shift < 0.01 meters (1cm)

**Validation:**
- Kolmogorov-Smirnov test for normality of each lane cluster
- Reports KS statistic and p-values

## Configuration Parameters

### Network Segmentation
- `qb_threshold`: QuickBundles distance threshold (default: 20.0m)
- `min_bundle_size`: Minimum trajectories per bundle (default: 3)
- `f_q_diverge`: Diverge node threshold factor (default: 0.035)
- `f_q_merge`: Merge node threshold factor (default: 0.027)

### Centerline Construction
- `s_star_threshold`: Dissimilarity threshold (default: 0.60)
- `dx`: Longitudinal sampling interval (default: 10m)
- `epsilon_threshold`: Smoother convergence (default: 1e-5)

### Lane Identification
- `min_std`: Minimum lane standard deviation (default: 0.90m)
- `max_std`: Maximum lane standard deviation (default: 1.02m)
- `convergence_threshold`: Centerline correction limit (default: 0.01m)

## Output Interpretation

### Lane Statistics
- **Mean distance**: Lateral offset from centerline (meters)
- **Standard deviation**: Lane width variability (should be 0.90-1.02m)
- **Point count**: Number of trajectory points in lane

### Validation Metrics
- **KS statistic**: Kolmogorov-Smirnov test statistic
- **P-value**: Statistical significance (>0.05 indicates normality)
- **Centerline convergence**: Number of correction iterations

### Expected Results
- Lane widths around 3.75m (standard highway lane)
- Standard deviations within constrained range
- Normal distribution of points within lanes (high p-values)

## Performance Considerations

### Computational Complexity
- **Step 1**: O(n²) for trajectory clustering
- **Step 2**: O(n²) for Fréchet distance matrix
- **Step 3**: O(k*m*i) where k=clusters, m=points, i=iterations

### Memory Requirements
- Scales with number of trajectory points
- Fréchet distance matrix is largest memory consumer
- Consider data sampling for very large datasets

### Optimization Tips
- Use smaller bounding boxes for faster processing
- Reduce trajectory point density if memory constrained
- Adjust QuickBundles threshold for different road types

## Validation Against Paper

The implementation has been validated to match the paper's methodology:

- ✅ QuickBundles replaces simplified DBSCAN clustering
- ✅ Incidence analysis with calibrated thresholds
- ✅ Complete smoother algorithm implementation
- ✅ Two-stage outlier removal process
- ✅ Constrained GMM with std dev enforcement
- ✅ Iterative centerline correction loop
- ✅ KS test for final validation

## Troubleshooting

### Common Issues

**"DiPy not available" warning:**
- Install dipy: `pip install dipy`
- Fallback DBSCAN clustering will be used automatically

**"Not enough trajectories" error:**
- Increase bounding box size or reduce filtering
- Lower `min_bundle_size` parameter

**"Could not construct centerline" error:**
- Check trajectory quality and density
- Adjust `s_star_threshold` parameter

**Memory errors with large datasets:**
- Process smaller geographic regions
- Reduce trajectory sampling density
- Use data chunking approach

### Parameter Tuning

For different road types, consider adjusting:
- **Urban roads**: Lower `qb_threshold` (10-15m)
- **Highways**: Higher `qb_threshold` (20-30m)
- **Complex intersections**: Lower `min_bundle_size` (2)
- **Sparse data**: Higher `s_star_threshold` (0.70-0.80)

## File Structure

```
arman/
├── README_IMPLEMENTATION.md     # This documentation
├── requirements.txt             # Python dependencies
├── main.py                     # Original pipeline script
├── test_implementation.py      # Comprehensive test suite
├── data_loader.py              # Geolife data loading utilities
├── step1_network_segmentation.py  # QuickBundles + incidence analysis
├── step2_centerline_construction.py  # Fréchet + smoother algorithm
├── step3_lane_identification.py   # Constrained GMM + correction
└── utils.py                    # Utility functions
```

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{arman2021lane,
  title={Lane-level routable digital map reconstruction for motorway networks using low-precision GPS data},
  author={Arman, [First Name] and [Other Authors]},
  journal={[Journal Name]},
  year={2021}
}
```

## License

This implementation is provided for research and educational purposes. Please respect the original paper's contributions and cite appropriately.
