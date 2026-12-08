from data_io.trajectory import load_trajectory
from config import TRAJECTORY_FILE

from visualization.animate import animate_d2min_defects_overlay_3d
from analysis.d2min.comparison import compute_d2min_defect_stats, print_d2min_edge_effect
from visualization.plot import plot_d2min_defect_comparison, plot_d2min_edge_effect

if __name__ == "__main__":
    trajectory = load_trajectory(TRAJECTORY_FILE)

    stats = compute_d2min_defect_stats(trajectory)
    plot_d2min_defect_comparison(stats)
    print_d2min_edge_effect(stats["edge_effect"])
    plot_d2min_edge_effect(stats["edge_effect"])

    # animate_d2min_defects_overlay_3d(trajectory)

    print("Done.")