# =============================================================
# scripts/run_full_pipeline.py
#
# The whole analysis of the active dataset (config.ACTIVE_DATASET) in one run. It combines the stages of
# the single entry points that gave the results of the Zr-Cu simulation; nothing in it depends on the
# composition (elements, species pairs, cutoffs and radii come from the dataset, config.DATASETS).
#
#   holes        partial g(r) of every species pair (scripts/run_pair_correlation.py; the curves the cutoffs and
#                atomic radii come from), FFT holes (not KDTree): frame-0 check (scripts/demo_holes_fft.py) + hole
#                animation
#   defects      graph defects: statistics and tracking (scripts/run_defect_stats.py) + defect-cluster animation
#   projection   time-integrated hole / defect-cluster maps and their cross-correlation
#                (scripts/build_projection_maps.py)
#   abtem        the two saved maps against the abTEM virtual bright-field image (the comparison at the end of
#                scripts/simulate_4dstem.py); needs outputs/simulate_4dstem_<tag>/4d_stem.zarr, and is skipped
#                (with a message) while that simulation does not exist
#   d2min        D2min histogram and map (scripts/run_d2min.py), D2min vs. defects and vs. distance to
#                holes (scripts/run_d2min_*_comparison.py), 3D D2min animation
#                (scripts/build_d2min_animations.py)
#   pca_global   full-system PCA = soft modes, TLS, comparison with D2min, per-element statistics, soft atoms
#                as sources of D2min, softness vs. holes and defects (scripts/run_soft_mode_tls_pipeline.py).
#                No distribution animations; the animation of the two 3D maps (D2min and softness) is kept.
#   pca_local    moving-window PCA next to the full-system one (scripts/run_local_pca.py); saves local_pca.npz
#   pca_local_softness
#                softness of the local PCA vs. holes and defects (scripts/run_local_pca.py). A stage of its own:
#                it takes the windows from local_pca.npz (the local PCA is not computed again), and it is hours of
#                eigendecompositions -- progress is printed and the running result is saved to local_softness.npz
#                (a stopped stage goes on from there, a finished one is read back). Run it alone
#                (--only pca_local_softness): then one thread per numeric library is set before numpy is loaded,
#                which the decomposition needs (with several threads inside every worker it was 100 times slower);
#                a speed check at its start stops it with a message if the decomposition is still far too slow
#
# Not included: PCA convergence and reliability, 4D-STEM simulation, pypty.
#
# Outputs: outputs/run_full_pipeline_<tag>/<stage>/ (utils.get_output_dir()), one sub-directory per stage, file names
# as in the single scripts;
# the four softness-vs-holes/defects plots of the local PCA carry the prefix local_pca_ (the global ones
# have the same names in the single scripts). All settings are in config.py (PIPELINE_*, and the ones the
# single stages use: LOCAL_PCA_*, SOFTNESS_*, TLS_*, ...).
#
#   python scripts/run_full_pipeline.py                  every stage
#   python scripts/run_full_pipeline.py --only d2min pca_local
#   python scripts/run_full_pipeline.py --only pca_local_softness     the softness of an existing local_pca.npz
#   python scripts/run_full_pipeline.py --skip holes defects
#   python scripts/run_full_pipeline.py --resume          leave out the stages a former run has finished
# A stage that fails does not stop the others; the exit status is 1 if any did. Every finished stage leaves the
# marker file .done_<stage> in the output folder, next to the stage folders (--resume reads them; delete a marker to run that stage again;
# a stage that is run again without --resume loses its marker first, so a failed rerun never counts as done).
# =============================================================

import argparse
import contextlib
import io
import os
import time
import traceback
import types

import sys


def _requested_only(argv):
    """The stage names after --only on the command line (needed before numpy is imported, i.e. before argparse runs)."""
    names = []
    for i, arg in enumerate(argv):
        if arg == "--only":
            for name in argv[i + 1:]:
                if name.startswith("-"):
                    break
                names.append(name)
        elif arg.startswith("--only="):
            names.append(arg.split("=", 1)[1])
    return names


# The stage pca_local_softness is one 90 x 90 eigendecomposition per window and frame, in parallel threads. It needs ONE
# thread per numeric library: with several BLAS / OpenMP threads inside every worker it was 100 times slower on the
# home PC. The libraries read these variables when numpy is imported, so they are set here, before it (a value set in
# the shell, e.g. OMP_NUM_THREADS=8, is replaced). Only for a run of that stage alone: the other stages use the threads of BLAS.
if _requested_only(sys.argv[1:]) == ["pca_local_softness"]:
    for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_name] = "1"

import numpy as np

from analysis.d2min.comparison import (
    compute_d2min_defect_stats, compute_d2min_edge_effect, compute_d2min_hole_distance_stats,
    print_d2min_edge_effect,
)
from analysis.d2min.compute import compute_d2min, d2min_trajectory, mean_structure_positions
from analysis.projection_maps import (
    build_cumulative_maps, compare_abtem_to_projection_maps, compute_cross_correlation,
)
from analysis.soft_modes.comparison import run_full_comparison
from analysis.soft_modes.element_stats import (
    get_element_symbols, mode_dominant_elements, persistence_above_threshold, persistence_by_element,
    print_element_table, score_by_element,
)
from analysis.soft_modes.local_pca import (
    local_pca_analysis, order_locality, print_local_pca, save_local_pca, window_spatial_extent,
)
from analysis.soft_modes.local_pca_dips import (
    dip_atom_diagnostics, dip_investigation_arrays, global_participation_dip, investigate_dip_modes,
    largest_soft_dip, low_window_page, print_dip_investigation, write_dip_csv,
)
from analysis.soft_modes.local_softness import local_softness_trajectory
from analysis.soft_modes.modes import (
    participation_spectrum, soft_mode_analysis_2d_slices, soft_mode_analysis_3d, softness_trajectory,
)
from analysis.soft_modes.pca_reliability import _effective_frames, _flat
from analysis.soft_modes.softness_holes_defects import (
    defect_groups_per_frame, hole_proximity_groups, softness_by_defect, softness_by_hole_proximity,
)
from analysis.soft_modes.source import soft_source_analysis
from analysis.soft_modes.tls import (
    bimodality_test_batch, candidate_diagnostics, detect_tls_amplitude, detect_tls_direct,
    detect_tls_direct_2d_slices, mode_amplitude_diagnostics,
)
from config import (
    D2MIN_QUANTILE_THRESHOLD, D2MIN_TOP_FRACTION, DEFECT_K,
    LOCAL_PCA_CONSISTENCY_OFFSETS_FRACTION, LOCAL_PCA_CONSISTENCY_OFFSETS_MAX,
    LOCAL_PCA_CONSISTENCY_SHARES, LOCAL_PCA_DIP_MAX_MODES, LOCAL_PCA_DIP_PROMINENCE,
    LOCAL_PCA_DIP_QUANTILES, LOCAL_PCA_DIP_REL_HEIGHT, LOCAL_PCA_DIP_SEARCH, LOCAL_PCA_DIP_TOP_ATOMS,
    LOCAL_PCA_MIN_SHARED_WEIGHT, LOCAL_PCA_N_COMPARE_MODES, LOCAL_PCA_N_GLOBAL_MODES, LOCAL_PCA_N_NULL,
    LOCAL_PCA_SAVE_EIGENVECTORS, LOCAL_PCA_STEP, LOCAL_PCA_SUBSPACE_DIMS_FRACTION,
    LOCAL_PCA_SUBSPACE_DIMS_MAX, LOCAL_PCA_TRACK_MAX_RANK, LOCAL_PCA_TRACK_THRESHOLD,
    LOCAL_PCA_WINDOW_MODE, LOCAL_PCA_WINDOW_SIZE,
    LOCAL_PCA_DIP_ATOM_N_MODES, LOCAL_PCA_DIP_ATOM_WINDOW_QUANTILE, LOCAL_PCA_LOW_WINDOWS_COLS,
    LOCAL_PCA_LOW_WINDOWS_DPI, LOCAL_PCA_LOW_WINDOWS_QUANTILE, LOCAL_PCA_LOW_WINDOWS_ROWS, LOCAL_PCA_SOFT_DIP_MAX_MODE,
    PCA_PARTICIPATION_DIP_MAX_MODES, PCA_PARTICIPATION_DIP_PROMINENCE, PCA_PARTICIPATION_DIP_REL_HEIGHT,
    PCA_PARTICIPATION_DIP_SEARCH, PCA_PARTICIPATION_DIP_ZOOM_FRACTION, PCA_PARTICIPATION_DIP_ZOOM_MIN_MODES,
    MAX_SOFT_NB, N_SOFT_MODES, N_Z_SLICES, PCA_PARTICIPATION_N_NULL,
    PIPELINE_ABTEM_DETECTOR, PIPELINE_AMPLITUDE_N_MODES, PIPELINE_D2MIN_HOLE_N_BINS,
    PIPELINE_D2MIN_HOLE_SMOOTH, PIPELINE_DEFECT_STATS_FRAMES, PIPELINE_LOCAL_COMPACT_RATIO,
    PIPELINE_LOCAL_N_RANDOM_GROUPS, PIPELINE_PERSISTENCE_QUANTILE, PIPELINE_TLS_CANDIDATE_FRACTION,
    PIPELINE_TLS_CANDIDATE_MIN, PIPELINE_TLS_CANDIDATE_N_MODES,
    SOFT_MODE_PR_MAX, SOFTNESS_DISTRIBUTION_BINS, TLS_DELTA_BIC_THRESHOLD, TLS_MAX_PARTICIPATION_RATIO, TLS_MIN_SWITCHES,
    TLS_MIN_WEIGHT_FRACTION, TLS_SEPARATION_THRESHOLD, TRAJECTORY_FILE, VOXEL_EDGE,
    output_folder,
)
from cutoffs import CUTOFF_DICT, PARTIAL_CUTOFFS, PARTIAL_PEAKS
from data_io.trajectory import load_trajectory
from graph.build import atoms_to_pyg
from graph.defects import (
    build_defect_subgraph, classify_defects_statistical, compute_degree_deficit, compute_degrees,
    track_defects_over_time,
)
from holes.fft import analyze_frame
from utils import compute_displacements, get_output_dir, partial_pair_correlations, unwrap_positions
from visualization.animate import (
    animate_d2min_3d, animate_d2min_softness_side_by_side, animate_defects, animate_holes_fft,
)
from visualization.plot import (
    plot_cross_correlation, plot_d2min_by_soft_neighbours, plot_d2min_defect_comparison,
    plot_d2min_edge_effect, plot_d2min_hole_distance, plot_d2min_histogram, plot_d2min_map, plot_dip_eigenvectors,
    plot_distribution_by_element, plot_global_participation, plot_local_consistency,
    plot_local_consistency_landscapes, plot_local_participation, plot_local_pca_spectra,
    plot_local_vs_global, plot_map, plot_mode_amplitude_distribution, plot_mode_amplitude_grid,
    plot_mode_atom_distribution_by_element, plot_participation_spectrum, plot_roc_curve,
    plot_soft_tls_scatter, plot_softness_defect_comparison, plot_softness_distribution_by_defect_degree,
    plot_softness_distribution_by_hole_proximity, plot_softness_hole_distance, plot_softness_map,
    plot_partial_pair_correlations, plot_virtual_detector_heatmap,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def _check_modules_come_from_this_folder():
    """
    Stop before anything is written when a top-level module or package of the project (config, cutoffs, utils, data_io,
    ...) was imported from anywhere but its place in PROJECT_ROOT, the folder above this script. Python looks on sys.path
    first and in the editable install (pip install -e .) only after that, so a copy of config.py / utils.py / a package
    in site-packages, in PYTHONPATH, in scripts/, or in the folder of an older install wins over this folder. The run
    would then work with the dataset (config.ACTIVE_DATASET) and the code of that copy -- its output folder
    outputs/run_full_pipeline_<tag>/ and its .done_<stage> markers (--resume) -- whatever config.py of this folder says.
    The message goes to stdout: slurm/run_full_pipeline.sh sends that to slurm/output_logs/slurm_pipeline_<job>.out, which is the file that
    is read.
    """
    top_level = {n[:-3] for n in os.listdir(PROJECT_ROOT) if n.endswith(".py") and n != "setup.py"}
    top_level |= {n for n in os.listdir(PROJECT_ROOT) if os.path.isfile(os.path.join(PROJECT_ROOT, n, "__init__.py"))}
    stray = {}
    for name in sorted(top_level):
        path = getattr(sys.modules.get(name), "__file__", None)
        expected = (os.path.join(PROJECT_ROOT, name + ".py"), os.path.join(PROJECT_ROOT, name, "__init__.py"))
        if path and os.path.realpath(path) not in [os.path.realpath(e) for e in expected]:
            stray[name] = os.path.realpath(path)
    if stray:
        listing = "\n".join(f"  {name:<14}{path}" for name, path in stray.items())
        dataset = getattr(sys.modules.get("config"), "ACTIVE_DATASET", "?")
        print(f"Project modules were not imported from {PROJECT_ROOT}:\n{listing}\n"
              f"(the config that was imported has ACTIVE_DATASET = {dataset!r}: the dataset, the output folder and the "
              f"--resume markers follow that, not {PROJECT_ROOT}/config.py).\n"
              f"Another copy of the project comes before the editable install on Python's path: a non-editable install "
              f"(pip list | grep -i glass) or a folder in PYTHONPATH (echo $PYTHONPATH). Remove it, then run  pip install -e .  "
              f"in {PROJECT_ROOT}  and start again.", flush=True)
        raise SystemExit(1)


_check_modules_come_from_this_folder()
OUTPUT_DIR = get_output_dir()      # outputs/run_full_pipeline_<tag>/

STAGES = ("holes", "defects", "projection", "abtem", "d2min", "pca_global", "pca_local", "pca_local_softness")


_current_stage = [None]            # the stage that is running: its outputs go into OUTPUT_DIR/<stage>/


def _stage_dir(stage=None):
    """Sub-directory of a stage (default: the running one)."""
    stage = stage or _current_stage[0]
    return OUTPUT_DIR if stage is None else os.path.join(OUTPUT_DIR, stage)


def _out(name, stage=None):
    """Path of an output file of a stage (default: the running one; another stage's name to read its files)."""
    return os.path.join(_stage_dir(stage), name)


@contextlib.contextmanager
def _stage_outputs(stage):
    """
    Everything the stage writes goes into OUTPUT_DIR/<stage>/: the paths made with _out(), and the files that the
    library functions write to their default place -- every project module keeps that place in its OUTPUT_DIR
    (= the folder of this script, utils.get_output_dir()), which is set to the stage folder for the time of the stage.
    A stage folder that stays empty is removed.
    """
    directory = os.path.join(OUTPUT_DIR, stage)
    os.makedirs(directory, exist_ok=True)
    redirected = [m for m in list(sys.modules.values())
                  if isinstance(m, types.ModuleType) and m is not sys.modules[__name__]
                  and vars(m).get("OUTPUT_DIR") == OUTPUT_DIR]
    for m in redirected:
        m.OUTPUT_DIR = directory
    _current_stage[0] = stage
    try:
        yield directory
    finally:
        _current_stage[0] = None
        for m in redirected:
            m.OUTPUT_DIR = OUTPUT_DIR
        try:
            os.rmdir(directory)
        except OSError:
            pass


def _marker(stage):
    """File that says the stage has finished (written after it, read by --resume)."""
    return os.path.join(OUTPUT_DIR, f".done_{stage}")


# Per-frame groups of the softness comparisons: FFT hole peaks and defects are redetected on every frame,
# which is the expensive part, and the full-system and the local PCA use the same groups -- computed once.
_groups = {}


def _hole_groups(trajectory):
    if "holes" not in _groups:
        _groups["holes"] = hole_proximity_groups(trajectory)
    return _groups["holes"]


def _defect_groups(trajectory):
    if "defects" not in _groups:
        _groups["defects"] = defect_groups_per_frame(trajectory)
    return _groups["defects"]


# =============================================================
# 1. FFT holes
# =============================================================

def stage_holes(trajectory):
    # partial g(r) of every species pair: the curves the graph-edge cutoffs and the atomic radii of the hole finder
    # come from (scripts/run_pair_correlation.py)
    plot_partial_pair_correlations(partial_pair_correlations(trajectory), PARTIAL_CUTOFFS, PARTIAL_PEAKS,
                                   save_path=_out("partial_pair_correlation.png"))

    # frame-0 check of the hole finder (scripts/demo_holes_fft.py)
    Vcell, Vloch, hole_positions, hole_strengths = analyze_frame(trajectory[0])
    print(f"Voxel edge : {VOXEL_EDGE} Å")
    print(f"Holes found (frame 0): {len(hole_positions)}")
    print(f"Vcell  min={Vcell.min():.3f}  max={Vcell.max():.3f}  "
          f"mean={Vcell.mean():.3f}  std={Vcell.std():.3f}")
    del Vcell, Vloch

    animate_holes_fft(trajectory)


# =============================================================
# 2. Defects
# =============================================================

def stage_defects(trajectory):
    # statistics and tracking (scripts/run_defect_stats.py)
    frames = trajectory if PIPELINE_DEFECT_STATS_FRAMES is None else trajectory[:PIPELINE_DEFECT_STATS_FRAMES]
    graphs = [atoms_to_pyg(atoms) for atoms in frames]

    g       = graphs[0]
    degrees = compute_degrees(g)
    Z       = g.x.view(-1)
    deficit = compute_degree_deficit(degrees, Z)
    defects = classify_defects_statistical(degrees, Z, k=DEFECT_K)

    print(f"Defects in first frame: {defects.sum().item()}")

    subgraph, _ = build_defect_subgraph(g, defects)
    print("Defect subgraph:", subgraph)

    tracks = track_defects_over_time(graphs)
    print(f"Tracked defects: {len(tracks)}")
    avg_life = sum(len(t) for t in tracks.values()) / len(tracks) if tracks else 0
    print(f"Average defect lifetime: {avg_life:.1f} frames")
    del graphs

    animate_defects(trajectory)


# =============================================================
# 3. Projection maps
# =============================================================

def stage_projection(trajectory):
    # cumulative maps and their cross-correlation (scripts/build_projection_maps.py)
    cumulative_holes, cumulative_clusters = build_cumulative_maps(trajectory)

    holes_path    = _out("cumulative_hole_map.npy")
    clusters_path = _out("cumulative_cluster_map.npy")
    np.save(holes_path, cumulative_holes)
    np.save(clusters_path, cumulative_clusters)

    plot_map(
        cumulative_holes, "Time-Integrated Hole Activity",
        colorbar_label="Cumulative free-volume density (a.u.)",
    )
    plot_map(
        cumulative_clusters, "Time-Integrated Defect Cluster Activity",
        colorbar_label="Cumulative defect density (a.u.)",
    )

    xcorr = compute_cross_correlation(cumulative_holes, cumulative_clusters)
    plot_cross_correlation(xcorr)


def stage_abtem(trajectory):
    # both saved maps against the abTEM virtual bright-field image (the comparison at the end of scripts/simulate_4dstem.py)
    holes_path    = _out("cumulative_hole_map.npy", "projection")
    clusters_path = _out("cumulative_cluster_map.npy", "projection")
    if not (os.path.exists(holes_path) and os.path.exists(clusters_path)):
        raise FileNotFoundError(f"no projection maps in {_stage_dir('projection')}/ -- run the stage projection first")

    zarr_path = os.path.join("outputs", output_folder("simulate_4dstem"), "4d_stem.zarr")
    if not os.path.exists(zarr_path):
        print(f"No abTEM simulation of this dataset ({zarr_path} does not exist): the comparison of the "
              f"projection maps with it is skipped. Make the simulation with scripts/simulate_4dstem.py "
              f"(sbatch slurm/run_simulate.sh), then run  python scripts/run_full_pipeline.py --only abtem")
        return "skipped"            # nothing was done: no done-marker, --resume tries it again

    import abtem
    diffraction_patterns = abtem.from_zarr(zarr_path)
    bf_image, _ = plot_virtual_detector_heatmap(
        diffraction_patterns, title="Virtual Bright-Field Image",
        save_path=_out("virtual_bright_field.png"), **PIPELINE_ABTEM_DETECTOR,
    )
    compare_abtem_to_projection_maps(bf_image, holes_path=holes_path, clusters_path=clusters_path)


# =============================================================
# 4. D2min and its comparisons
# =============================================================

def stage_d2min(trajectory):
    from ase.data import chemical_symbols

    # histogram and map (scripts/run_d2min.py): D2min between the mean structure and the last frame
    for (z_i, z_j), r in PARTIAL_CUTOFFS.items():
        print(f"{chemical_symbols[z_i]}-{chemical_symbols[z_j]} cutoff (cutoffs.py, g(r)-derived): {r:.3f} A")

    atoms_ref = trajectory[0].copy()
    atoms_ref.positions = mean_structure_positions(trajectory)
    d2min, F_all = compute_d2min(atoms_ref, trajectory[-1])
    valid = ~np.isnan(d2min)
    print(f"\nD^2_min computed for {valid.sum()}/{len(d2min)} atoms "
          f"({(~valid).sum()} skipped, insufficient neighbors).")
    print(f"D^2_min range:  [{np.nanmin(d2min):.4f}, {np.nanmax(d2min):.4f}] A^2")
    print(f"D^2_min mean:   {np.nanmean(d2min):.4f} A^2")
    print(f"D^2_min median: {np.nanmedian(d2min):.4f} A^2")

    plot_d2min_histogram(d2min)
    plot_d2min_map(trajectory[0], d2min)

    # comparisons (scripts/run_d2min_defect_comparison.py, scripts/run_d2min_hole_comparison.py)
    stats = compute_d2min_defect_stats(trajectory)
    plot_d2min_defect_comparison(stats)
    print_d2min_edge_effect(stats["edge_effect"])      # edge effect of the mean-structure reference
    plot_d2min_edge_effect(stats["edge_effect"], save_path=_out("d2min_edge_effect.png"))

    stats = compute_d2min_hole_distance_stats(trajectory, n_bins=PIPELINE_D2MIN_HOLE_N_BINS)
    plot_d2min_hole_distance(stats, smooth=PIPELINE_D2MIN_HOLE_SMOOTH)

    # animation (scripts/build_d2min_animations.py)
    animate_d2min_3d(trajectory)


# =============================================================
# 5. Full-system PCA (scripts/run_soft_mode_tls_pipeline.py without the distribution animations)
# =============================================================

def stage_pca_global(trajectory):
    n_atoms = len(trajectory[0])
    elements = get_element_symbols(trajectory[0])

    # --- 1. 3D soft-mode analysis ---
    print("\n=== 3D soft-mode analysis ===")
    modes_3d = soft_mode_analysis_3d(
        trajectory, n_soft_modes=N_SOFT_MODES, pr_max=SOFT_MODE_PR_MAX,
    )
    dominant_elements_3d, dominant_tally_3d = mode_dominant_elements(
        modes_3d["eigenvectors"], elements, mode_mask=modes_3d["soft_mode_mask"],
    )
    print(f"  dominant element of the soft/localized modes: {dominant_tally_3d}")
    plot_participation_spectrum(
        modes_3d["eigenvalues"], modes_3d["participation"],
        soft_mode_mask=modes_3d["soft_mode_mask"], elements=dominant_elements_3d,
        save_path=_out("participation_spectrum_3d.png"),
    )
    # n_part = PR*N of EVERY full-system mode (T-1) against mode index, with the shifted-column null
    # (same displacement matrix as soft_mode_analysis_3d)
    _pos_full = unwrap_positions(np.array([a.positions for a in trajectory]),
                                 np.array([a.cell.array.diagonal() for a in trajectory]))
    _u_full, _ = compute_displacements(_pos_full)
    del _pos_full
    gp = participation_spectrum(_u_full, n_null=PCA_PARTICIPATION_N_NULL)
    del _u_full
    # deepest dip of that curve: marked in it, its mode amplitudes, and the curve zoomed in around it
    dip = global_participation_dip(
        gp["n_participating"], PCA_PARTICIPATION_DIP_PROMINENCE, PCA_PARTICIPATION_DIP_REL_HEIGHT,
        search=PCA_PARTICIPATION_DIP_SEARCH, max_modes=PCA_PARTICIPATION_DIP_MAX_MODES,
        zoom_fraction=PCA_PARTICIPATION_DIP_ZOOM_FRACTION, zoom_min_modes=PCA_PARTICIPATION_DIP_ZOOM_MIN_MODES)
    plot_global_participation(gp, dip=dip, save_path=_out("participation_npart_3d.png"))
    if dip is None:
        print("  no dip in the full-system participation curve (PCA_PARTICIPATION_DIP_PROMINENCE)")
    else:
        print(f"  deepest dip of the full-system participation curve: mode {dip['minimum']} "
              f"(n_part = {gp['n_participating'][dip['minimum']]:.1f}), modes {dip['first']}-{dip['last']}")
        dip_diag = mode_amplitude_diagnostics(
            {"amplitudes": gp["amplitudes"], "eigenvalues": gp["eigenvalues"],
             "participation": gp["n_participating"] / gp["n_atoms"]}, mode_idx=dip["modes"])
        dip_diag["title"] = f"P(a_n) of the modes at the deepest dip of the participation curve (mode {dip['minimum']})"
        plot_mode_amplitude_grid(dip_diag, ncols=min(4, len(dip["modes"])),
                                 save_path=_out("participation_npart_dip_amplitudes.png"))
        plot_global_participation(gp, dip=dip, zoom=True, save_path=_out("participation_npart_dip_zoom.png"))
    del gp["amplitudes"]
    # with which atoms is each mode populated? one figure per element
    plot_mode_atom_distribution_by_element(
        modes_3d["eigenvectors"], elements, soft_mode_mask=modes_3d["soft_mode_mask"],
        save_dir=_stage_dir(),
    )
    plot_softness_map(trajectory[0], modes_3d["softness"],
                      save_path=_out("softness_map_3d_flat.png"),
                      title="Soft-Spot Map (3D analysis, x-y projection)")
    plot_softness_map(trajectory[0], modes_3d["softness_pr_weighted"],
                      save_path=_out("softness_map_3d_pr_weighted.png"),
                      title="Soft-Spot Map (3D, participation-weighted)")

    # --- 2. 2D per-slice soft-mode analysis ---
    print(f"\n=== 2D soft-mode analysis ({N_Z_SLICES} slices) ===")
    modes_2d = soft_mode_analysis_2d_slices(
        trajectory, n_slices=N_Z_SLICES,
        n_soft_modes=N_SOFT_MODES, pr_max=SOFT_MODE_PR_MAX,
    )
    plot_softness_map(trajectory[0], modes_2d["softness"],
                      save_path=_out("softness_map_2d_overview.png"),
                      title="Soft-Spot Map (2D per-slice analysis, all slices combined)")
    plot_softness_map(trajectory[0], modes_2d["softness_pr_weighted"],
                      save_path=_out("softness_map_2d_overview_pr_weighted.png"),
                      title="Soft-Spot Map (2D per-slice, participation-weighted, all slices combined)")
    del modes_2d

    # --- 3a. TLS detection: Method A (direct/structural), 3D ---
    # Only the softest atoms from step 1 are tested -- TLS are expected to be rare.
    print("\n=== TLS detection: Method A (direct/structural), 3D ===")
    n_candidates = max(PIPELINE_TLS_CANDIDATE_MIN, int(n_atoms * PIPELINE_TLS_CANDIDATE_FRACTION + 1e-9))
    candidates = modes_3d["softness"].argsort()[::-1][:n_candidates]
    tls_A_3d = detect_tls_direct(
        trajectory, atom_indices=candidates, cutoff=CUTOFF_DICT,
        delta_bic_threshold=TLS_DELTA_BIC_THRESHOLD,
        separation_threshold=TLS_SEPARATION_THRESHOLD,
        min_weight_fraction=TLS_MIN_WEIGHT_FRACTION,
        min_switches=TLS_MIN_SWITCHES,
    )
    print(f"  {tls_A_3d['is_tls'].sum()} / {len(tls_A_3d['atom_indices'])} "
          f"candidate atoms flagged as TLS (direct method).")

    # one P(a_n) / a_n(t) grid per structure-based TLS candidate (none -> nothing is drawn), in tls_candidates/
    # (the per-file "Saved:" lines are left out: there can be hundreds; one summary line is printed instead)
    os.makedirs(_out("tls_candidates"), exist_ok=True)
    tls_candidates = np.where(tls_A_3d["is_tls"])[0]
    for atom in tls_candidates:
        for sel, tag in [("softest", "softest_modes"), ("largest_swing", "strongest_modes")]:
            cand_diag = candidate_diagnostics(tls_A_3d, modes_3d, atom, n_modes=PIPELINE_TLS_CANDIDATE_N_MODES,
                                              mode_selection=sel)
            with contextlib.redirect_stdout(io.StringIO()):
                plot_mode_amplitude_grid(
                    cand_diag, save_path=_out(os.path.join("tls_candidates", f"tls_candidate_atom_{atom}_{tag}.png")))
    if len(tls_candidates):
        print(f"  Amplitude plots of the softest and of the strongest modes saved for {len(tls_candidates)} TLS "
              f"candidate atoms ({2 * len(tls_candidates)} files): {_out('tls_candidates')}/")

    # --- 3b. TLS detection: Method B (mode-amplitude bimodality), 3D ---
    print("\n=== TLS detection: Method B (mode-amplitude bimodality), 3D ===")
    tls_B_3d = detect_tls_amplitude(
        modes_3d,
        delta_bic_threshold=TLS_DELTA_BIC_THRESHOLD,
        separation_threshold=TLS_SEPARATION_THRESHOLD,
        min_weight_fraction=TLS_MIN_WEIGHT_FRACTION,
        min_switches=TLS_MIN_SWITCHES,
    )
    print(f"  {tls_B_3d['is_bimodal_mode'].sum()} / {len(tls_B_3d['checked_modes'])} checked soft modes are bimodal; "
          f"{tls_B_3d['is_tls_mode'].sum()} of them have a participation ratio below {TLS_MAX_PARTICIPATION_RATIO} "
          f"(TLS-like): {tls_B_3d['is_tls'].sum()} atoms flagged.")

    amp_diag = mode_amplitude_diagnostics(modes_3d, n_modes=PIPELINE_AMPLITUDE_N_MODES)
    plot_mode_amplitude_grid(amp_diag, save_path=_out("mode_amplitude_distributions_3d.png"))

    if len(tls_B_3d["tls_mode_idx"]) > 0:
        example_mode = int(tls_B_3d["tls_mode_idx"][0])
        a_n = modes_3d["amplitudes"][:, example_mode][None, :, None]
        fit = bimodality_test_batch(a_n)
        gmm_fit = {"means": fit["means"][0], "sigmas": fit["sigmas"][0], "weights": fit["weights"][0]}
        plot_mode_amplitude_distribution(
            modes_3d["amplitudes"][:, example_mode], gmm_fit=gmm_fit,
            label=f"mode {example_mode}",
            save_path=_out("example_tls_mode_amplitude.png"),
        )
    else:
        print("  (no bimodal modes found -- skipping example amplitude plot)")

    # --- 3c. TLS detection, 2D per-slice, Method A ---
    print("\n=== TLS detection: 2D per-slice, Method A ===")
    tls_A_2d = detect_tls_direct_2d_slices(
        trajectory, n_slices=N_Z_SLICES, cutoff=CUTOFF_DICT,
        delta_bic_threshold=TLS_DELTA_BIC_THRESHOLD,
        separation_threshold=TLS_SEPARATION_THRESHOLD,
        min_weight_fraction=TLS_MIN_WEIGHT_FRACTION,
        min_switches=TLS_MIN_SWITCHES,
    )
    for s, slc in enumerate(tls_A_2d["slices"]):
        if slc is None:
            continue
        print(f"  slice {s}: {slc['is_tls'].sum()} TLS candidates "
              f"/ {len(slc['atom_indices'])} atoms analyzed.")
    del tls_A_2d

    # --- 4. Comparisons ---
    print("\n=== Comparing soft spots, TLS, and D^2_min ===")
    # simple union-style combined TLS score: amplitude-method score, bumped for atoms the direct method also flagged
    tls_score_combined = tls_B_3d["tls_score"].copy()
    tls_score_combined[tls_A_3d["is_tls"]] += 1.0

    comparison = run_full_comparison(
        trajectory, modes_3d["softness"], tls_score_combined, cutoff=CUTOFF_DICT,
        quantile_threshold=D2MIN_QUANTILE_THRESHOLD, top_frac=D2MIN_TOP_FRACTION,
    )

    print("\n-- Soft spots vs. TLS --")
    st = comparison["soft_vs_tls"]
    print(f"  Spearman r = {st['spearman_r']:.3f} (p={st['spearman_p']:.2e})")
    if "jaccard_top_softness_vs_tls" in st:
        print(f"  Jaccard(top-softness set, TLS set) = {st['jaccard_top_softness_vs_tls']:.3f}")
    plot_soft_tls_scatter(modes_3d["softness"], tls_score_combined, save_path=_out("soft_vs_tls.png"))

    print("\n-- Soft spots -> D^2_min --")
    sd = comparison["soft_vs_d2min"]
    print(f"  Spearman r = {sd['spearman_r']:.3f} (p={sd['spearman_p']:.2e}), AUC = {sd['auc']:.3f}")
    print(f"  Enrichment (top {D2MIN_TOP_FRACTION:.0%} softest): "
          f"{sd['enrichment']['enrichment']:.2f}x mean D^2_min")
    plot_roc_curve(sd["fpr"], sd["tpr"], sd["auc"],
                   title="Soft spots predicting D²_min",
                   save_path=_out("roc_soft_vs_d2min.png"))

    print("\n-- TLS -> D^2_min --")
    td = comparison["tls_vs_d2min"]
    print(f"  Spearman r = {td['spearman_r']:.3f} (p={td['spearman_p']:.2e}), AUC = {td['auc']:.3f}")
    print(f"  Enrichment (top {D2MIN_TOP_FRACTION:.0%} by TLS score): "
          f"{td['enrichment']['enrichment']:.2f}x mean D^2_min")
    plot_roc_curve(td["fpr"], td["tpr"], td["auc"],
                   title="TLS candidates predicting D²_min",
                   save_path=_out("roc_tls_vs_d2min.png"))

    # --- 5. Element statistics ---
    print("\n=== Element statistics ===")
    print("\nComputing per-frame softness and D^2_min trajectories "
          "(used for persistence + distribution plots below)...")
    # Reference for both: the MEAN STRUCTURE of the whole trajectory (unwrapped, time-average position per
    # atom), fixed for every frame -- so neither field grows with the frame number. Softness uses ALL modes
    # of each window (no n_soft_modes cap, no minimum number of frames).
    _positions = np.array([a.positions for a in trajectory])
    _box = np.array([a.cell.array.diagonal() for a in trajectory])
    _, mean_positions = compute_displacements(unwrap_positions(_positions, _box))
    del _positions, _box
    d2min_series, frame_indices_traj = d2min_trajectory(
        trajectory, t0=0, frame_step=1, cutoff=CUTOFF_DICT,
        reference_positions=mean_positions,
    )
    softness_series, softness_pr_series, _ = softness_trajectory(
        trajectory, t0=0, frame_step=1, pr_max=SOFT_MODE_PR_MAX,
        checkpoint=_out("softness_trajectory.npz"),
    )

    # "mean"/"median" are across atoms of that element of each atom's single whole-trajectory softness score;
    # "enrichment" = (element's share among the top 10% highest-scoring atoms) / (its share of the population)
    print("\n-- softness by element --")
    softness_el = score_by_element(modes_3d["softness"], elements)
    softness_pr_el = score_by_element(modes_3d["softness_pr_weighted"], elements)
    print_element_table({
        el: {
            "mean": softness_el["by_element"][el]["mean"],
            "median": softness_el["by_element"][el]["median"],
            "enrichment": softness_el["by_element"][el]["enrichment"],
            "pr_weighted_mean": softness_pr_el["by_element"][el]["mean"],
            "pr_weighted_median": softness_pr_el["by_element"][el]["median"],
            "pr_weighted_enrichment": softness_pr_el["by_element"][el]["enrichment"],
        }
        for el in softness_el["by_element"]
    })
    for pair, stats in softness_el["pairwise_tests"].items():
        print(f"  {pair}: p = {stats['p_value']:.2e}")

    print("\n-- D^2_min by element --")
    d2min_el = score_by_element(comparison["soft_vs_d2min"]["d2min"], elements)
    print_element_table({
        el: {"mean": s["mean"], "median": s["median"], "enrichment": s["enrichment"]}
        for el, s in d2min_el["by_element"].items()
    })
    for pair, stats in d2min_el["pairwise_tests"].items():
        print(f"  {pair}: p = {stats['p_value']:.2e}")

    print(f"\n-- persistence by element (fraction of the trajectory each atom spends above the "
          f"{PIPELINE_PERSISTENCE_QUANTILE:.0%} quantile of the population) --")
    persistence_d2min = persistence_by_element(
        persistence_above_threshold(d2min_series, quantile=PIPELINE_PERSISTENCE_QUANTILE), elements)
    persistence_softness = persistence_by_element(
        persistence_above_threshold(softness_series, quantile=PIPELINE_PERSISTENCE_QUANTILE), elements)
    print_element_table({
        el: {
            "d2min_mean": persistence_d2min[el]["mean_persistence"],
            "d2min_median": persistence_d2min[el]["median_persistence"],
            "softness_mean": persistence_softness[el]["mean_persistence"],
            "softness_median": persistence_softness[el]["median_persistence"],
        }
        for el in persistence_d2min
    })

    # distributions by element (static plots of the whole-trajectory averages; no distribution animations)
    print("\n-- distributions by element --")
    plot_distribution_by_element(
        softness_series, elements, xlabel="Softness score (a.u.)",
        title="Average Softness Distribution by Element",
        bins=SOFTNESS_DISTRIBUTION_BINS,
        save_path=_out("distribution_softness_by_element_average.png"),
    )
    plot_distribution_by_element(
        softness_pr_series, elements, xlabel="PR-weighted softness score (a.u.)",
        title="Average PR-Weighted Softness Distribution by Element",
        bins=SOFTNESS_DISTRIBUTION_BINS,
        save_path=_out("distribution_softness_pr_weighted_by_element_average.png"),
    )
    plot_distribution_by_element(
        d2min_series, elements, xlabel="D²_min (Å²)",
        title="Average D²_min Distribution by Element",
        bins=SOFTNESS_DISTRIBUTION_BINS,
        save_path=_out("distribution_d2min_by_element_average.png"),
    )

    # the two 3D maps (D2min and softness) side by side, without the distributions; reuses the series above
    print("\n-- D^2_min / softness 3D maps animation --")
    animate_d2min_softness_side_by_side(
        trajectory, cutoff=CUTOFF_DICT, elements=elements,
        d2min_series=d2min_series, softness_series=softness_series,
        show_distributions=False,
        save_path=_out("d2min_softness_maps_side_by_side_3d.mp4"),
    )

    # --- 6. Are soft atoms "sources" of plastic activity? ---
    # WHERE: is D^2_min elevated next to soft atoms? (final frame, D^2_min from the mean structure)
    # WHEN: do soft atoms cross a D^2_min threshold before their neighbours? (needs a field that GROWS from a
    #   fixed starting frame, so it uses D^2_min(0 -> t))
    # Raw D^2_min and D^2_min minus its thermal baseline, against a null with soft labels permuted within
    # (element, CN) groups.
    # D^2_min of the mean-structure reference is largest in the first and last frames for a reason that has nothing to do
    # with rearrangements (the mean is built from the frames it is compared with). How much of it that is, and what is
    # left, before the final frame is used below; the "excess" has the predicted part subtracted
    # (config.D2MIN_EDGE_CORRECTION).
    edge_effect = compute_d2min_edge_effect(trajectory, d2min_series, cutoff=CUTOFF_DICT)
    print_d2min_edge_effect(edge_effect)
    plot_d2min_edge_effect(edge_effect, save_path=_out("d2min_edge_effect.png"))

    print("\n=== Are soft atoms sources of plastic activity? ===")
    print("  (raw = D^2_min; excess = D^2_min minus its thermal baseline)")
    labels = {"raw": "raw", "excess": "excess"}

    where = soft_source_analysis(
        trajectory, modes_3d["softness"], d2min_series, cutoff=CUTOFF_DICT,
        soft_frac=D2MIN_TOP_FRACTION, reference="mean", temporal=False,
        max_group=MAX_SOFT_NB,
    )
    print("\n-- WHERE: non-soft atoms next to a soft atom minus those that are not "
          "(final frame, A^2) --")
    print_element_table({
        labels[k]: {"observed": f["spatial"]["observed"], "null": f["spatial"]["null_mean"],
                    "null_std": f["spatial"]["null_std"], "z": f["spatial"]["z"]}
        for k, f in where["fields"].items()
    }, row_label="field", col_width=12)
    print("\n-- D^2_min of non-soft atoms vs. number of soft neighbours --")
    by_k_raw = where["fields"]["raw"]["spatial"]["by_n_soft_neighbours"]
    by_k_exc = where["fields"]["excess"]["spatial"]["by_n_soft_neighbours"]
    print_element_table({
        f"{k}{'+' if k == MAX_SOFT_NB else ''} soft nb": {
            "n_atoms": by_k_raw[k][0], "raw": by_k_raw[k][1], "excess": by_k_exc[k][1],
        } for k in sorted(by_k_raw)
    }, row_label="group", col_width=14)
    plot_d2min_by_soft_neighbours(
        where["n_soft_neighbours"], where["soft_mask"],
        values={"raw D²_min": np.asarray(d2min_series)[-1],
                "excess (D²_min - thermal baseline)": where["excess"][-1]},
        null={"raw D²_min": where["fields"]["raw"]["spatial"]["null_by_n_soft_neighbours"],
              "excess (D²_min - thermal baseline)":
                  where["fields"]["excess"]["spatial"]["null_by_n_soft_neighbours"]},
        save_path=_out("d2min_by_soft_neighbours.png"),
    )

    print("\nComputing D^2_min(0 -> t) for the temporal test...")
    d2min_from_first, _ = d2min_trajectory(trajectory, t0=0, frame_step=1, cutoff=CUTOFF_DICT,
                                           reference="first")
    when = soft_source_analysis(
        trajectory, modes_3d["softness"], d2min_from_first, cutoff=CUTOFF_DICT,
        soft_frac=D2MIN_TOP_FRACTION, reference="first", spatial=False,
    )
    del d2min_from_first
    print("\n-- WHEN: bond (soft atom, non-soft neighbour), lag = onset_neighbour - "
          "onset_soft (frames; > 0: soft atom first) --")
    print_element_table({
        labels[k]: {"n_bonds": f["temporal"]["n_bonds"], "mean_lag": f["temporal"]["mean_lag"],
                    "null": f["temporal"]["mean_lag_null_mean"], "z": f["temporal"]["mean_lag_z"],
                    "soft_first": f["temporal"]["frac_soft_first"],
                    "null_frac": f["temporal"]["frac_null_mean"], "z_frac": f["temporal"]["frac_z"]}
        for k, f in when["fields"].items()
    }, row_label="field", col_width=12)

    # --- 7. Softness vs. free-volume holes (FFT peaks) and structural defects ---
    # Holes: FFT peaks redetected on every frame, atoms grouped by their distance to the nearest peak
    # (SOFTNESS_HOLE_N_BINS groups, quantiles of that frame). Defects: counted anew on every frame (graph with
    # the fixed g(r) cutoff, coordination statistics of that frame), degree of defect in SOFTNESS_DEFECT_K_LEVELS.
    # Definitions: analysis/soft_modes/softness_holes_defects.py.
    print("\n=== Softness vs. holes (FFT) and defects (per frame) ===")
    hole_stats = softness_by_hole_proximity(softness_series, _hole_groups(trajectory))
    plot_softness_distribution_by_hole_proximity(
        hole_stats, title="Softness distribution by distance to nearest hole peak (global PCA)",
        save_path=_out("softness_distribution_hole_distance.png"),
    )
    plot_softness_hole_distance(
        hole_stats, title="Softness by distance to nearest hole peak (global PCA)",
        save_path=_out("softness_hole_distance.png"),
    )

    defect_stats = softness_by_defect(softness_series, _defect_groups(trajectory), frame_indices_traj)
    print(f"  defect atoms per frame: mean {defect_stats['mask'].sum(axis=1).mean():.1f} / {n_atoms} "
          f"({defect_stats['defect_fraction'].mean():.1%}; per-frame range {defect_stats['defect_fraction'].min():.1%}"
          f" - {defect_stats['defect_fraction'].max():.1%}); mean atoms per degree-of-defect group: "
          f"{np.round(defect_stats['group_counts'].mean(axis=0), 1).tolist()}")
    plot_softness_distribution_by_defect_degree(
        defect_stats, title="Softness distribution by degree of defect (global PCA)",
        save_path=_out("softness_distribution_defect_degree.png"),
    )
    plot_softness_defect_comparison(
        defect_stats, title="Softness by defect membership (global PCA)",
        save_path=_out("softness_defect_comparison.png"),
    )


# =============================================================
# 6. Local (moving-window) PCA (scripts/run_local_pca.py)
# =============================================================

def stage_pca_local(trajectory):
    # Same displacement matrix as the soft-mode analysis: unwrapped, from the time-averaged
    # structure.
    box = np.array([a.cell.array.diagonal() for a in trajectory])
    positions = unwrap_positions(np.array([a.positions for a in trajectory]), box)
    u, mean_pos = compute_displacements(positions)
    del positions

    # Effective number of independent frames, only used to print the white-noise range with T_eff
    # (pooled over all coordinates; see run_pca_convergence.py for the per-mode values).
    t_eff = _effective_frames(_flat(u))

    print("\n=== Local (moving-window) PCA ===")
    if LOCAL_PCA_WINDOW_MODE == "neighborhood":
        off_diagonal = max(np.abs(a.cell.array - np.diag(np.diag(a.cell.array))).max() for a in trajectory)
        if off_diagonal > 1e-6:
            raise RuntimeError("neighbourhood windows need an orthorhombic cell "
                               "(the periodic neighbour search uses the edge lengths)")
    res = local_pca_analysis(
        u, window_size=LOCAL_PCA_WINDOW_SIZE, step=LOCAL_PCA_STEP,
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
    random_windows = np.array([rng.choice(N, n_at, replace=False) for _ in range(PIPELINE_LOCAL_N_RANDOM_GROUPS)])
    rg_index = window_spatial_extent(mean_pos, res["windows"], box[0])
    rg_random = window_spatial_extent(mean_pos, random_windows, box[0])
    res["spatial"] = {"radius_of_gyration_index_windows": rg_index, "radius_of_gyration_random_groups": rg_random}
    print(f"\n  radius of gyration of the {n_at}-atom windows: median {np.median(rg_index):.1f} Å "
          f"(random groups of {n_at} atoms: {np.median(rg_random):.1f} Å)"
          + ("  -> windows are NOT spatially compact"
             if np.median(rg_index) > PIPELINE_LOCAL_COMPACT_RATIO * np.median(rg_random)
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
        symbols = np.array(trajectory[0].get_chemical_symbols())
        cutoff = {(chemical_symbols[a], chemical_symbols[b]): r for (a, b), r in CUTOFF_DICT.items()}
        inv = investigate_dip_modes(res, u, symbols, mean_pos, box[0], cutoff,
                                    max_modes=LOCAL_PCA_DIP_MAX_MODES, quantiles=LOCAL_PCA_DIP_QUANTILES,
                                    top_atoms=LOCAL_PCA_DIP_TOP_ATOMS)
        print_dip_investigation(inv)
        res["dip_investigation"] = dip_investigation_arrays(inv)
        write_dip_csv(inv, _out("local_pca_dip_atoms.csv"))
        plot_mode_amplitude_grid(inv["amplitude_diag"], ncols=len(inv["classes"]),
                                 save_path=_out("local_pca_dip_amplitudes.png"))
        plot_dip_eigenvectors(inv, save_path=_out("local_pca_dip_eigenvectors.png"))

        # softest / strongest modes of the participating atoms of the first and the deepest dip
        os.makedirs(_out("local_pca_dip_atoms"), exist_ok=True)
        for name, diag in dip_atom_diagnostics(res, u, symbols, quantile=LOCAL_PCA_DIP_ATOM_WINDOW_QUANTILE,
                                               n_modes=LOCAL_PCA_DIP_ATOM_N_MODES):
            plot_mode_amplitude_grid(diag, save_path=_out(os.path.join("local_pca_dip_atoms", f"{name}.png")))

        # the largest dip at the soft end: its mode in the other windows of low participation, most two-peaked first
        soft_mode = largest_soft_dip(res["dips"], LOCAL_PCA_SOFT_DIP_MAX_MODE)
        if soft_mode is None:
            print(f"  no dip below local mode {LOCAL_PCA_SOFT_DIP_MAX_MODE}: no low-participation window page")
        else:
            diag = low_window_page(res, u, soft_mode, quantile=LOCAL_PCA_LOW_WINDOWS_QUANTILE,
                                   n_panels=LOCAL_PCA_LOW_WINDOWS_COLS * LOCAL_PCA_LOW_WINDOWS_ROWS,
                                   delta_bic_threshold=TLS_DELTA_BIC_THRESHOLD, separation_threshold=TLS_SEPARATION_THRESHOLD,
                                   min_weight_fraction=TLS_MIN_WEIGHT_FRACTION, min_switches=TLS_MIN_SWITCHES)
            plot_mode_amplitude_grid(diag, ncols=LOCAL_PCA_LOW_WINDOWS_COLS, dpi=LOCAL_PCA_LOW_WINDOWS_DPI,
                                     save_path=_out("local_pca_dip_low_windows.png"))

    plot_local_pca_spectra(res, save_path=_out("local_pca_spectra.png"))
    plot_local_participation(res, save_path=_out("local_pca_participation.png"))
    plot_local_vs_global(res, save_path=_out("local_pca_vs_global.png"))
    plot_local_consistency(res, save_path=_out("local_pca_consistency.png"))
    plot_local_consistency_landscapes(res, save_path=_out("local_pca_consistency_landscapes.html"))
    save_local_pca(res, _out("local_pca.npz"),
                   eigenvectors_dtype=np.float32 if LOCAL_PCA_SAVE_EIGENVECTORS else None)


# =============================================================
# 7. Softness of the local PCA vs. holes and defects (scripts/run_local_pca.py)
# =============================================================

def stage_pca_local_softness(trajectory):
    # Softness of the local PCA vs. free-volume holes (FFT peaks) and structural defects.
    # Per-atom, per-frame softness: for every window the softness of its atoms from the frames 0..t (all modes,
    # as softness_trajectory), averaged over all windows that contain the atom (analysis/soft_modes/local_softness.py).
    # Then the same comparisons as the full-system softness (analysis/soft_modes/softness_holes_defects.py).
    # The windows are those of the saved local PCA (pca_local/local_pca.npz); the local PCA itself is not computed again.
    # The softness is NOT read from local_pca.npz (that file holds the modes of the whole trajectory only): it is one
    # eigendecomposition per window and frame, which takes hours; it saves its running result to local_softness.npz.
    print("\n=== Local-PCA softness vs. holes (FFT) and defects (per frame) ===")
    local_pca_file = _out("local_pca.npz", "pca_local")
    if not os.path.exists(local_pca_file):
        raise FileNotFoundError(f"{local_pca_file} does not exist: run the stage pca_local first")
    with np.load(local_pca_file) as z:
        windows = z["windows"]
    print(f"  windows of {local_pca_file}: {windows.shape[0]} x {windows.shape[1]} atoms")

    box = np.array([a.cell.array.diagonal() for a in trajectory])
    positions = unwrap_positions(np.array([a.positions for a in trajectory]), box)
    u, mean_pos = compute_displacements(positions)
    del positions

    softness_local, n_windows_per_atom = local_softness_trajectory(u, windows,
                                                                   checkpoint=_out("local_softness.npz"))
    del u
    print(f"  windows containing an atom: min {n_windows_per_atom.min()}, "
          f"median {np.median(n_windows_per_atom):.0f}, max {n_windows_per_atom.max()}")

    hole_stats = softness_by_hole_proximity(softness_local, _hole_groups(trajectory))
    plot_softness_distribution_by_hole_proximity(
        hole_stats, title="Softness distribution by distance to nearest hole peak (local PCA)",
        save_path=_out("local_pca_softness_distribution_hole_distance.png"))
    plot_softness_hole_distance(
        hole_stats, title="Softness by distance to nearest hole peak (local PCA)",
        save_path=_out("local_pca_softness_hole_distance.png"))

    defect_stats = softness_by_defect(softness_local, _defect_groups(trajectory))
    print(f"  defect atoms per frame: mean {defect_stats['mask'].sum(axis=1).mean():.1f} / {len(mean_pos)} "
          f"({defect_stats['defect_fraction'].mean():.1%}; per-frame range {defect_stats['defect_fraction'].min():.1%}"
          f" - {defect_stats['defect_fraction'].max():.1%}); mean atoms per degree-of-defect group: "
          f"{np.round(defect_stats['group_counts'].mean(axis=0), 1).tolist()}")
    plot_softness_distribution_by_defect_degree(
        defect_stats, title="Softness distribution by degree of defect (local PCA)",
        save_path=_out("local_pca_softness_distribution_defect_degree.png"))
    plot_softness_defect_comparison(
        defect_stats, title="Softness by defect membership (local PCA)",
        save_path=_out("local_pca_softness_defect_comparison.png"))


STAGE_FUNCTIONS = {
    "holes": stage_holes,
    "defects": stage_defects,
    "projection": stage_projection,
    "abtem": stage_abtem,
    "d2min": stage_d2min,
    "pca_global": stage_pca_global,
    "pca_local": stage_pca_local,
    "pca_local_softness": stage_pca_local_softness,
}


def _format_time(seconds):
    h, rest = divmod(int(round(seconds)), 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full analysis pipeline of the active dataset.")
    parser.add_argument("--only", nargs="+", choices=STAGES, metavar="STAGE",
                        help=f"run only these stages (of: {', '.join(STAGES)})")
    parser.add_argument("--skip", nargs="+", choices=STAGES, default=[], metavar="STAGE",
                        help="leave these stages out")
    parser.add_argument("--resume", action="store_true",
                        help="leave out the stages that an earlier run has finished (marker files .done_<stage> "
                             "in the output folder)")
    args = parser.parse_args()
    stages = [s for s in STAGES if (args.only is None or s in args.only) and s not in args.skip]
    already_done = [s for s in stages if args.resume and os.path.exists(_marker(s))]
    stages = [s for s in stages if s not in already_done]
    if already_done:
        print(f"--resume: finished in an earlier run, left out: {', '.join(already_done)}")
    if not stages:
        parser.error("no stage left to run" if not already_done else "every stage is finished already (--resume)")

    trajectory = load_trajectory(TRAJECTORY_FILE)
    print(f"Loaded {len(trajectory)} frames, {len(trajectory[0])} atoms "
          f"({dict(zip(*np.unique(get_element_symbols(trajectory[0]), return_counts=True)))}).")
    print(f"Stages: {', '.join(stages)}   (outputs in {OUTPUT_DIR}/<stage>/)")

    results = {}
    for stage in stages:
        print(f"\n{'=' * 70}\n=== Stage: {stage}\n{'=' * 70}")
        t0 = time.time()
        if os.path.exists(_marker(stage)):
            os.remove(_marker(stage))
        try:
            with _stage_outputs(stage):
                outcome = STAGE_FUNCTIONS[stage](trajectory)
            if outcome == "skipped":
                results[stage] = ("skipped", time.time() - t0)
            else:
                results[stage] = ("done", time.time() - t0)
                with open(_marker(stage), "w") as f:
                    f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        except Exception:
            traceback.print_exc()
            results[stage] = ("FAILED", time.time() - t0)

    print(f"\n{'=' * 70}\nFull pipeline: summary\n{'=' * 70}")
    for stage, (status, seconds) in results.items():
        print(f"  {stage:<12} {status:<7} {_format_time(seconds)}")
    if any(status == "FAILED" for status, _ in results.values()):
        raise SystemExit(1)
    print("\nDone.")
