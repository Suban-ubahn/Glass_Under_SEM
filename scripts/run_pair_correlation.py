# =============================================================
# scripts/run_pair_correlation.py -- entry point
#
# Partial radial pair correlation functions g_ij(r) of the active dataset (config.ACTIVE_DATASET), one panel per
# species pair, with the first peak (graph-edge distance, atomic radii) and the first minimum (neighbour cutoff)
# that cutoffs.py takes from the same curves. Output: outputs/run_pair_correlation_<tag>/partial_pair_correlation.png
# =============================================================

from cutoffs import PARTIAL_CUTOFFS, PARTIAL_PEAKS


if __name__ == "__main__":
    from data_io.trajectory import load_trajectory
    from utils import partial_pair_correlations
    from visualization.plot import plot_partial_pair_correlations

    trajectory = load_trajectory()
    print(f"Loaded {len(trajectory)} frames, {len(trajectory[0])} atoms each.")

    plot_partial_pair_correlations(partial_pair_correlations(trajectory), PARTIAL_CUTOFFS, PARTIAL_PEAKS)
