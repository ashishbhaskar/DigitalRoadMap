#!/usr/bin/env python
"""Generate three-stage hierarchical clustering visualization.

Simply runs main.py's process_trajectories and captures matplotlib plots,
then recreates them with proper metre labels.
"""

from pathlib import Path
import sys
import matplotlib.pyplot as plt

# Add package to path
CURRENT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = CURRENT_DIR.parent
REPO_ROOT = PACKAGE_ROOT.parent
for path in (PACKAGE_ROOT, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.append(str(path))

from methods.proposed_method.src.main import process_trajectories

# Monkey-patch to capture plot data
CAPTURED_PLOTS = []

original_show = plt.show

def capture_show():
    """Capture current figure instead of showing it."""
    fig = plt.gcf()
    # Extract data from all axes
    plot_data = []
    for ax in fig.get_axes():
        lines_data = []
        for line in ax.get_lines():
            lines_data.append({
                'x': line.get_xdata().copy(),
                'y': line.get_ydata().copy(),
                'color': line.get_color(),
                'alpha': line.get_alpha() or 1.0,
            })
        plot_data.append(lines_data)
    
    if plot_data and plot_data[0]:  # Only capture if there's data
        CAPTURED_PLOTS.append(plot_data)
    
    plt.close(fig)

plt.show = capture_show


def recreate_plot(plot_data, ax, title):
    """Recreate a plot from captured data."""
    for line_info in plot_data[0]:  # Assuming single subplot
        ax.plot(line_info['x'], line_info['y'], 
               color=line_info['color'], 
               alpha=line_info['alpha'],
               linewidth=0.6)
    ax.set_xlabel('s(m)')
    ax.set_ylabel('d(m)')
    ax.set_title(title)
    ax.grid(False)


def main():
    data_path = "polys/traj_data/merge/trajectory.pkl"
    output_path = Path("methods/proposed_method/output/merged_hierarchical_stages_metric.png")
    
    print("Running LaneID clustering...")
    _ = process_trajectories(
        data_path,
        min_samples=5,
        max_level=6,
        min_distance=0.1,
        verbose=True,
        show_plots=True  # This will trigger our capture
    )
    
    # Restore original show
    plt.show = original_show
    
    print(f"\nCaptured {len(CAPTURED_PLOTS)} plots")
    
    if len(CAPTURED_PLOTS) < 3:
        print(f"Warning: Only captured {len(CAPTURED_PLOTS)} plots, need at least 3")
        return
    
    # Select 3 representative stages
    # Usually: first few are level 0, then level 1, etc.
    stage1_idx = 0  # First clustering view
    stage2_idx = 1  # After first split
    stage3_idx = min(2, len(CAPTURED_PLOTS) - 1)  # After further split
    
    # Create output figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    recreate_plot(CAPTURED_PLOTS[stage1_idx], axes[0], "Stage 1")
    recreate_plot(CAPTURED_PLOTS[stage2_idx], axes[1], "Stage 2")
    recreate_plot(CAPTURED_PLOTS[stage3_idx], axes[2], "Stage 3")
    
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
