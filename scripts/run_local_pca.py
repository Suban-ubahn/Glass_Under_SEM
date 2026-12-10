# =============================================================
# scripts/run_local_pca.py
#
# Moving-window (local) PCA next to the full-system PCA: does decomposing a few atoms at a time
# identify collective fluctuations more reliably with 101 frames?
#   1. windows: LOCAL_PCA_WINDOW_MODE = "neighborhood" (centre atom + its n-1 nearest neighbours, minimum image on
#      the time-averaged positions; every LOCAL_PCA_STEP-th atom is a centre) or "index" (atoms 0..n-1, 1..n, 2..n+1, ...);
#      LOCAL_PCA_WINDOW_SIZE atoms per window
#   2. covariance + full eigen-decomposition of every window, eigenvalues, eigenvectors,
#      participation ratios (same mass weighting / displacement / periodic-boundary conventions
#      as the full-system soft-mode PCA)
#   3. comparison with the full-system PCA: eigenvalues, eigenvectors (normalised overlaps with the
#      global modes restricted to the window), leading eigenspaces (principal angles)
#   4. are the same local modes found in overlapping windows?
#   5. shifted-column null (chance level of every number above)
#   6. dips of the median participation curve (LOCAL_PCA_DIP_*): detected automatically, marked in the plots,
#      compared with the global modes / followed across windows even beyond LOCAL_PCA_N_COMPARE_MODES, and the modes
#      at the dips investigated (P(a_n), real-space eigenvectors, dominant atoms: analysis/soft_modes/local_pca_dips.py)
# Independent of the TLS detection pipeline. The mathematics, what the comparison can and cannot show,
# and the difference between numerical resolution and statistical accuracy are in the header of
# analysis/soft_modes/local_pca.py. All parameters are in config.py (LOCAL_PCA_*).
#
# Outputs go to outputs/run_local_pca_<tag>/ (see utils.get_output_dir()).
# =============================================================

import os

import numpy as np

from analysis.soft_modes.local_pca import (
    local_pca_analysis, print_local_pca, save_local_pca, window_spatial_extent,
    order_locality,
)
from analysis.soft_modes.local_pca_dips import (
    investigate_dip_modes, write_dip_csv, dip_investigation_arrays, print_dip_investigation,
    dip_atom_diagnostics, largest_soft_dip, low_window_page,
)
from analysis.soft_modes.pca_reliability import _flat, _effective_frames
from analysis.soft_modes.local_softness import local_softness_trajectory
from analysis.soft_modes.softness_holes_defects import (
    hole_proximity_groups, defect_groups_per_frame,
    softness_by_hole_proximity, softness_by_defect,
)
from config import (
    TLS_DELTA_BIC_THRESHOLD, TLS_MIN_SWITCHES, TLS_MIN_WEIGHT_FRACTION, TLS_SEPARATION_THRESHOLD,
    LOCAL_PCA_DIP_ATOM_N_MODES, LOCAL_PCA_DIP_ATOM_WINDOW_QUANTILE, LOCAL_PCA_LOW_WINDOWS_COLS,
    LOCAL_PCA_LOW_WINDOWS_DPI, LOCAL_PCA_LOW_WINDOWS_QUANTILE, LOCAL_PCA_LOW_WINDOWS_ROWS, LOCAL_PCA_SOFT_DIP_MAX_MODE,
    TRAJECTORY_FILE,
    LOCAL_PCA_WINDOW_MODE, LOCAL_PCA_WINDOW_SIZE, LOCAL_PCA_STEP, LOCAL_PCA_N_GLOBAL_MODES,
    LOCAL_PCA_SUBSPACE_DIMS_FRACTION, LOCAL_PCA_SUBSPACE_DIMS_MAX,
    LOCAL_PCA_CONSISTENCY_OFFSETS_FRACTION, LOCAL_PCA_CONSISTENCY_OFFSETS_MAX,
    LOCAL_PCA_N_COMPARE_MODES, LOCAL_PCA_CONSISTENCY_SHARES, LOCAL_PCA_TRACK_MAX_RANK,
    LOCAL_PCA_TRACK_THRESHOLD,
    LOCAL_PCA_MIN_SHARED_WEIGHT, LOCAL_PCA_N_NULL, LOCAL_PCA_SAVE_EIGENVECTORS,
    LOCAL_PCA_DIP_PROMINENCE, LOCAL_PCA_DIP_REL_HEIGHT, LOCAL_PCA_DIP_SEARCH, LOCAL_PCA_DIP_MAX_MODES,
    LOCAL_PCA_DIP_QUANTILES, LOCAL_PCA_DIP_TOP_ATOMS,
)
from data_io.trajectory import load_trajectory
from utils import get_output_dir, unwrap_positions, compute_displacements
from visualization.plot import (
    plot_local_pca_spectra, plot_local_participation, plot_local_vs_global, plot_local_consistency,
    plot_local_consistency_landscapes,
    plot_mode_amplitude_grid, plot_dip_eigenvectors,
    plot_softness_distribution_by_hole_proximity, plot_softness_distribution_by_defect_degree,
    plot_softness_hole_distance, plot_softness_defect_comparison,
)

OUTPUT_DIR = get_output_dir()


if __name__ == "__main__":
    trajectory = load_trajectory(TRAJECTORY_FILE)
    print(f"Loaded {len(trajectory)} frames, {len(trajectory[0])} atoms.")

    # Same displacement matrix as the soft-mode analysis: unwrapped, from the time-averaged
    # structure; the mass weighting is applied inside the PCA.
    box = np.array([a.cell.array.diagonal() for a in trajectory])
    positions = unwrap_positions(np.array([a.positions for a in trajectory]), box)
    u, mean_pos = compute_displacements(positions)
    masses = trajectory[0].get_masses()

    # Effective number of independent frames, only used to print the white-noise range with T_eff
    # (pooled over all coordinates; see run_pca_convergence.py for the per-mode values).
    t_eff = _effective_frames(_flat(u, masses))

    print("\n=== Local (moving-window) PCA ===")
    if LOCAL_PCA_WINDOW_MODE == "neighborhood":
        off_diagonal = max(np.abs(a.cell.array - np.diag(np.diag(a.cell.array))).max() for a in trajectory)
        if off_diagonal > 1e-6:
            raise SystemExit("neighbourhood windows need an orthorhombic cell (the periodic neighbour search uses the edge lengths)")
    res = local_pca_analysis(
        u, masses, window_size=LOCAL_PCA_WINDOW_SIZE, step=LOCAL_PCA_STEP,
        window_mode=LOCAL_PCA_WINDOW_MODE, mean_positions=mean_pos, box=box[0],
        n_global_modes=LOCAL_PCA_N_GLOBAL_MODES, subspace_dims=None,
        subspace_dims_fraction=LOCAL_PCA_SUBSPACE_DIMS_FRACTION, subspace_dims_max=LOCAL_PCA_SUBSPACE_DIMS_MAX,
        n_compare_modes=LOCAL_PCA_N_COMPARE_MODES, consistency_offsets=None,
        offsets_fraction=LOCAL_PCA_CONSISTENCY_OFFSETS_FRACTION, offsets_max=LOCAL_PCA_CONSISTENCY_OFFSETS_MAX,
        consistency_shares=LOCAL_PCA_CONSISTENCY_SHARES, track_max_rank=LOCAL_PCA_TRACK_MAX_RANK,
        track_threshold=LOCAL_PCA_TRACK_THRESHOLD, min_shared_weight=LOCAL_PCA_MIN_SHARED_WEIGHT,
        t_eff=t_eff, n_null=LOCAL_PCA_N_NULL, dip_prominence=LOCAL_PCA_DIP_PROMINENCE,
        dip_rel_height=LOCAL_PCA_DIP_REL_HEIGHT, dip_search=LOCAL_PCA_DIP_SEARCH)
    print_local_pca(res)

    # Is a window a compact neighbourhood? Radius of gyration of the windows against random groups of the
    # same number of atoms (neighbourhood windows: compact by construction; index windows: only if the atom
    # numbering follows space).
    rng = np.random.default_rng(0)
    n_at = res["windows"].shape[1]
    N = len(mean_pos)
    random_windows = np.array([rng.choice(N, n_at, replace=False) for _ in range(500)])
    rg_index = window_spatial_extent(mean_pos, res["windows"], box[0])
    rg_random = window_spatial_extent(mean_pos, random_windows, box[0])
    res["spatial"] = {"radius_of_gyration_index_windows": rg_index, "radius_of_gyration_random_groups": rg_random}
    print(f"\n  radius of gyration of the {n_at}-atom windows: median {np.median(rg_index):.1f} Å "
          f"(random groups of {n_at} atoms: {np.median(rg_random):.1f} Å)"
          + ("  -> windows are NOT spatially compact" if np.median(rg_index) > 0.8 * np.median(rg_random)
             else "  -> windows are spatially compact"))

    # How far apart are neighbouring columns of the heat maps? (neighbourhood windows: spatial Hilbert order of the centres)
    wi = res["windows_info"]
    if wi.get("spatial_order") is not None:
        cp, bx = wi["center_positions"], wi["box"]
        print(f"\n  heat map column order: median distance between the centres of neighbouring columns "
              f"{order_locality(cp, bx, wi['spatial_order']):.1f} Å in the spatial (Hilbert) order, "
              f"{order_locality(cp, bx):.1f} Å in atom-index order")

    # What the modes at the dips are: P(a_n), real-space eigenvectors, dominant atoms and their environment.
    # Cutoffs: first minima of the partial g(r) (cutoffs.py), by element symbol.
    if res["dips"] is not None and len(res["dips"]["modes"]):
        from ase.data import chemical_symbols
        from cutoffs import CUTOFF_DICT
        symbols = np.array(trajectory[0].get_chemical_symbols())
        cutoff = {(chemical_symbols[a], chemical_symbols[b]): r for (a, b), r in CUTOFF_DICT.items()}
        inv = investigate_dip_modes(res, u, masses, symbols, mean_pos, box[0], cutoff,
                                    max_modes=LOCAL_PCA_DIP_MAX_MODES, quantiles=LOCAL_PCA_DIP_QUANTILES,
                                    top_atoms=LOCAL_PCA_DIP_TOP_ATOMS)
        print_dip_investigation(inv)
        res["dip_investigation"] = dip_investigation_arrays(inv)
        write_dip_csv(inv, os.path.join(OUTPUT_DIR, "local_pca_dip_atoms.csv"))
        plot_mode_amplitude_grid(inv["amplitude_diag"], ncols=len(inv["classes"]),
                                 save_path=os.path.join(OUTPUT_DIR, "local_pca_dip_amplitudes.png"))
        plot_dip_eigenvectors(inv, save_path=os.path.join(OUTPUT_DIR, "local_pca_dip_eigenvectors.png"))

        # softest / strongest modes of the participating atoms of the first and the deepest dip
        os.makedirs(os.path.join(OUTPUT_DIR, "local_pca_dip_atoms"), exist_ok=True)
        for name, diag in dip_atom_diagnostics(res, u, masses, symbols, quantile=LOCAL_PCA_DIP_ATOM_WINDOW_QUANTILE,
                                               n_modes=LOCAL_PCA_DIP_ATOM_N_MODES):
            plot_mode_amplitude_grid(diag, save_path=os.path.join(OUTPUT_DIR, "local_pca_dip_atoms", f"{name}.png"))

        # the largest dip at the soft end: its mode in the other windows of low participation, most two-peaked first
        soft_mode = largest_soft_dip(res["dips"], LOCAL_PCA_SOFT_DIP_MAX_MODE)
        if soft_mode is None:
            print(f"  no dip below local mode {LOCAL_PCA_SOFT_DIP_MAX_MODE}: no low-participation window page")
        else:
            diag = low_window_page(res, u, masses, soft_mode, quantile=LOCAL_PCA_LOW_WINDOWS_QUANTILE,
                                   n_panels=LOCAL_PCA_LOW_WINDOWS_COLS * LOCAL_PCA_LOW_WINDOWS_ROWS,
                                   delta_bic_threshold=TLS_DELTA_BIC_THRESHOLD, separation_threshold=TLS_SEPARATION_THRESHOLD,
                                   min_weight_fraction=TLS_MIN_WEIGHT_FRACTION, min_switches=TLS_MIN_SWITCHES)
            plot_mode_amplitude_grid(diag, ncols=LOCAL_PCA_LOW_WINDOWS_COLS, dpi=LOCAL_PCA_LOW_WINDOWS_DPI,
                                     save_path=os.path.join(OUTPUT_DIR, "local_pca_dip_low_windows.png"))

    plot_local_pca_spectra(res, save_path=os.path.join(OUTPUT_DIR, "local_pca_spectra.png"))
    plot_local_participation(res, save_path=os.path.join(OUTPUT_DIR, "local_pca_participation.png"))
    plot_local_vs_global(res, save_path=os.path.join(OUTPUT_DIR, "local_pca_vs_global.png"))
    plot_local_consistency(res, save_path=os.path.join(OUTPUT_DIR, "local_pca_consistency.png"))
    plot_local_consistency_landscapes(res, save_path=os.path.join(OUTPUT_DIR, "local_pca_consistency_landscapes.html"))
    save_local_pca(res, os.path.join(OUTPUT_DIR, "local_pca.npz"),
                   eigenvectors_dtype=np.float32 if LOCAL_PCA_SAVE_EIGENVECTORS else None)

    # Softness of the local PCA vs. free-volume holes (FFT peaks) and structural defects.
    # Per-atom, per-frame softness: for every window the softness of its atoms from the frames 0..t (all modes,
    # as softness_trajectory), averaged over all windows that contain the atom (analysis/soft_modes/local_softness.py).
    # Then the same comparisons as the full-system softness in run_soft_mode_tls_pipeline.py
    # (analysis/soft_modes/softness_holes_defects.py): holes = FFT peaks redetected on every frame, defects =
    # counted anew on every frame (graph with the fixed g(r) cutoff).
    print("\n=== Local-PCA softness vs. holes (FFT) and defects (per frame) ===")
    softness_local, n_windows_per_atom = local_softness_trajectory(u, masses, res["windows"])
    print(f"  windows containing an atom: min {n_windows_per_atom.min()}, "
          f"median {np.median(n_windows_per_atom):.0f}, max {n_windows_per_atom.max()}")

    hole_groups = hole_proximity_groups(trajectory)
    hole_stats = softness_by_hole_proximity(softness_local, hole_groups)
    plot_softness_distribution_by_hole_proximity(
        hole_stats, title="Softness distribution by distance to nearest hole peak (local PCA)",
        save_path=os.path.join(OUTPUT_DIR, "softness_distribution_hole_distance.png"))
    plot_softness_hole_distance(
        hole_stats, title="Softness by distance to nearest hole peak (local PCA)",
        save_path=os.path.join(OUTPUT_DIR, "softness_hole_distance.png"))

    defect_groups = defect_groups_per_frame(trajectory)
    defect_stats = softness_by_defect(softness_local, defect_groups)
    print(f"  defect atoms per frame: mean {defect_stats['mask'].sum(axis=1).mean():.1f} / {len(mean_pos)} "
          f"({defect_stats['defect_fraction'].mean():.1%}; per-frame range {defect_stats['defect_fraction'].min():.1%}"
          f" - {defect_stats['defect_fraction'].max():.1%}); mean atoms per degree-of-defect group: "
          f"{np.round(defect_stats['group_counts'].mean(axis=0), 1).tolist()}")
    plot_softness_distribution_by_defect_degree(
        defect_stats, title="Softness distribution by degree of defect (local PCA)",
        save_path=os.path.join(OUTPUT_DIR, "softness_distribution_defect_degree.png"))
    plot_softness_defect_comparison(
        defect_stats, title="Softness by defect membership (local PCA)",
        save_path=os.path.join(OUTPUT_DIR, "softness_defect_comparison.png"))
