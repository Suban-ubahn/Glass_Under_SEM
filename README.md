# Glass Under SEM

Computational pipeline for studying the structure and dynamics of a Zr–Cu metallic glass under simulated electron-microscopy conditions.

The project combines **LAMMPS molecular-dynamics trajectories**, **free-volume (hole) analysis**, **graph-based structural defects**, **non-affine dynamics (D²min)**, **soft-mode / two-level-system (TLS) analysis**, **4D-STEM diffraction simulation** and **ptychographic reconstruction**, to ask how structural defects and dynamics relate to what an electron microscope can actually observe.

---

## Overview

```text
                         LAMMPS trajectory  (data/)
                                  │
      ┌───────────────┬───────────┼───────────────┬────────────────┐
      ▼               ▼           ▼               ▼                ▼
 Free volume     Structural   Non-affine      Soft modes /      4D-STEM
 (holes)         defects      dynamics        TLS               simulation
      │               │       (D²min)              │                │
      └───────┬───────┘           │                │                ▼
              ▼                   │                │          Ptychographic
     Projection maps &            │                │          reconstruction
     cross-correlation            │                │                │
              │                   │                │                │
              └───────────────────┴───────┬────────┴────────────────┘
                                          ▼
                       Comparisons (D²min vs defects / holes / soft spots,
                                    reconstruction vs ground truth)
```

---

## Quick start

```bash
git clone https://github.com/Suban-ubahn/Glass_Under_SEM.git
cd Glass_Under_SEM

conda create -n glass_sem_env python=3.11
conda activate glass_sem_env
pip install -r requirements.txt
pip install -e .          # (or: bash setup_env.sh, which does all of the above)
```

The editable install only puts the project root on `sys.path`, so that every script can `import config`, `import utils` and the packages (`holes`, `graph`, `analysis`, …) no matter where it is started from. Re-run it after pulling if a new top-level module appeared.

### Input data

The trajectory is **not tracked by git**. Put the LAMMPS dump here (the path is set by `TRAJECTORY_FILE` in `config.py`):

```text
data/trj.zr50cu50_6750_vib
```

A dump can also be generated here: `python scripts/generate_md.py` (cluster: `sbatch slurm/run_md.sh`) runs a LAMMPS melt-quench of the dataset `MD_DATASET` with the parameters of the `MD_*` block of `config.py` and writes the dump to that dataset's `trajectory_file` in `data/`.

### Datasets

`config.py` holds a `DATASETS` registry: for every dataset its `trajectory_file`, the LAMMPS `type_to_z` (type → atomic number), `sample_name` for the reconstruction and, optionally, `peak_search_window` (r-range in which the first peak of every partial g(r) is searched; it has to contain the first-neighbour peak of every species pair). `ACTIVE_DATASET` selects the dataset every analysis script works on. The key of an entry is the name of the dataset, named after the data: elements with their atomic percent, lowercase, then `_sim` for a simulation (`zr50cu50_sim`, `al40o60_sim`) or e.g. `_ptycho` for a measurement. Elements, species pairs, cutoffs, plot labels and the thickness / formula passed to pypty are derived from it, so a new composition needs only a new entry there. Every script writes to `outputs/<script_name>_<tag>/`, where `<tag>` is the name (key) of the dataset it works on (`config.output_folder()` is the one place that builds the name). Results of different datasets (simulations, ptychographic reconstructions of measurements, …) therefore never share a folder.

### Smoke test

```bash
python scripts/run_d2min.py        # quick; writes outputs/run_d2min_zr50cu50_sim/   (<tag> = name of the active dataset)
```

### Whole pipeline

```bash
bash scripts/run_pipeline.sh [--skip-diffraction] [--skip-animations]
```

```bash
python scripts/run_full_pipeline.py [--only STAGE ...] [--skip STAGE ...] [--resume]
```

`run_full_pipeline.py` runs the analysis of the active dataset in one process and one folder, `outputs/run_full_pipeline_<tag>/`, with one sub-directory per stage (`holes/`, `defects/`, `projection/`, `abtem/`, `d2min/`, `pca_global/`, `pca_local/`, `pca_local_softness/`; file names as in the single scripts). Stages, in this order:

| Stage | Contents (single scripts it combines) |
| --- | --- |
| `holes` | FFT holes (not KDTree): frame-0 check (`demo_holes_fft.py`), hole animation |
| `defects` | graph defect statistics and tracking (`run_defect_stats.py`), defect-cluster animation |
| `projection` | cumulative hole / defect-cluster maps and their cross-correlation (`build_projection_maps.py`) |
| `abtem` | both saved maps against the abTEM virtual bright-field image (the comparison at the end of `simulate_4dstem.py`); skipped with a message while `outputs/simulate_4dstem_<tag>/4d_stem.zarr` does not exist |
| `d2min` | D²min histogram and map (`run_d2min.py`), D²min vs. defects and vs. distance to holes (`run_d2min_*_comparison.py`), 3D animation (`build_d2min_animations.py`) |
| `pca_global` | full-system PCA: soft modes, TLS, softness vs. D²min, per-element statistics, soft atoms as sources, softness vs. holes and defects (`run_soft_mode_tls_pipeline.py`), without the distribution animations. The softness of every frame (the long step, one decomposition per window `[0, t]`) prints its progress and time left, and saves the finished frames to `pca_global/softness_trajectory.npz` (every `CHECKPOINT_EVERY_S` = 600 s and at the end): a stopped run goes on from there, a finished one is read back; the file is used only for the same coordinates and settings, otherwise it is ignored and computed again (delete it to compute it again) |
| `pca_local` | moving-window PCA (`run_local_pca.py`); saves `local_pca.npz` |
| `pca_local_softness` | softness of the local PCA vs. holes and defects (`run_local_pca.py`); the plots are named `local_pca_softness_*.png`. Reads the windows from `pca_local/local_pca.npz` (the local PCA is not computed again; `--only pca_local_softness`). It is hours of eigendecompositions and needs one thread per numeric library (set automatically when run alone with `--only pca_local_softness`; a speed check at the start stops it with a message if the decomposition is far too slow): it prints its progress and saves the running result to `pca_local_softness/local_softness.npz` (a stopped stage goes on from there, a finished one is read back; delete the file to compute it again) |

PCA convergence / reliability, the 4D-STEM simulation and pypty are not part of it. A stage that fails does not stop the others (the exit status is 1). Every finished stage leaves the marker file `.done_<stage>` in the output folder (next to the stage folders); `--resume` leaves out the stages that have one (a stage that is run again without `--resume` loses its marker first; a skipped `abtem` leaves none). The settings of the stages are the ones of the single scripts (`config.py`; the values that those scripts had written into their code are the `PIPELINE_*` constants). A movie has at most `ANIMATION_FPS` x `ANIMATION_MAX_SECONDS` = 120 frames (`config.py`): a longer trajectory is animated from its first frame on, only as far as that takes (the mean structure that D²min is measured from and the colour scale of the D²min map still come from the whole trajectory; the softness scale of the maps movie comes from the frames shown). The D²min 3D, defect-cluster and D²min / softness maps movies show those frames `ANIMATION_SLOWDOWN` = 20 % slower (9.6 frames per second, 12.5 s), the others at 12 frames per second. `scripts/simulate_4dstem.py` looks for the projection maps in `outputs/build_projection_maps_<tag>/`; to run it for a dataset whose maps come from this script, copy `projection/cumulative_hole_map.npy` and `projection/cumulative_cluster_map.npy` there.

---

## Conventions (read this first)

1. **Libraries vs. entry points.** The packages (`holes/`, `graph/`, `analysis/`, `diffraction/`, `visualization/`, `data_io/`, `md/`) only contain functions. They have no `__main__` blocks. Everything you *run* lives in `scripts/` (and `slurm/` for cluster jobs).
2. **Computation is separate from plotting.** Computation lives in `analysis/`, `holes/`, `graph/`, `diffraction/`. Every plotting function is in `visualization/plot.py`, animations in `visualization/animate/`.
3. **Every script writes only to `outputs/<script_name>_<tag>/`.** `<tag>` is the name of the active dataset (`ACTIVE_DATASET` in `config.py`): `python scripts/run_d2min.py` writes into `outputs/run_d2min_zr50cu50_sim/` for the Zr–Cu simulation, nothing else. See [Outputs](#outputs).
4. **Inputs go in `data/`, generated files in `outputs/`.** Both are gitignored.
5. **Constants live in `config.py`.** It contains only constants and is cheap to import in any environment (including the `pypty` env). Neighbour cutoffs derived from g(r) are computed in `cutoffs.py`, because importing that module reads the trajectory (cached in `.cutoff_cache.json`). Everything that depends on *which* dataset is analysed lives in the `DATASETS` registry of `config.py` (see [Datasets](#datasets)).

---

## Project structure

```text
Glass_Under_SEM/
├── config.py                 constants only (dataset registry, thresholds, MD and simulation parameters)
├── cutoffs.py                g(r)-derived neighbour cutoffs (PARTIAL_CUTOFFS, CUTOFF_DICT, …)
├── utils.py                  shared helpers: output folders, g(r), unwrapping, cutoff cache
│
├── data_io/trajectory.py     load_trajectory() – the one place the dump file is read
│
├── md/                       melt-quench MD generation: potentials.py, lammps_input.py (config.MD_* → LAMMPS input), run.py
│
├── holes/
│   ├── kdtree.py             voxel / KDTree free-volume detection
│   └── fft.py                FFT-convolution occupancy and hole field
│
├── graph/
│   ├── build.py              ASE Atoms → PyTorch-Geometric graph
│   ├── defects.py            coordination defects, clustering, tracking
│   └── gnn.py                GNN predicting atomic displacements
│
├── analysis/
│   ├── d2min/                compute.py (Falk–Langer D²min), comparison.py (vs defects / holes)
│   ├── soft_modes/           modes.py (quasi-harmonic soft modes), tls.py (TLS detection),
│   │                         source.py (soft atoms as sources of D²min), comparison.py,
│   │                         element_stats.py, pca_reliability.py (how far the PCA can be trusted),
│   │                         pca_convergence.py (ACF, T_eff, convergence), local_pca.py (moving-window PCA),
│   │                         local_pca_dips.py (modes at the dips of the participation curve)
│   ├── projection_maps.py    time-integrated hole/defect maps, cross-correlation
│   └── pypty_comparison.py   reconstruction vs ground-truth projected potential
│
├── diffraction/simulate.py   abTEM 4D-STEM / plane-wave simulation
│
├── visualization/
│   ├── plot.py               ALL static plotting functions
│   └── animate/              holes.py, defects.py, d2min.py, softness.py
│
├── scripts/                  every entry point (see the table below)
├── slurm/                    SLURM batch scripts: run_md.sh, run_simulate.sh, run_pypty.sh, _gpu_guard.sh
│
├── data/                     input trajectories          (gitignored)
└── outputs/                  everything generated        (gitignored)
```

---

## Scripts and where their results go

| Script | What it does | Output folder |
| --- | --- | --- |
| `generate_md.py` | LAMMPS melt-quench MD of `MD_DATASET` (`MD_*` in `config.py`); the final dump goes to `data/` | `outputs/generate_md_<tag>/` (input, log, raw dump) + the dump in `data/` |
| `run_d2min.py` | g(r) cutoffs, D²min histogram and map | `outputs/run_d2min_<tag>/` |
| `run_defect_stats.py` | graph defect statistics | `outputs/run_defect_stats_<tag>/` |
| `build_projection_maps.py` | cumulative hole / defect maps (`.npy`) + plots + cross-correlation | `outputs/build_projection_maps_<tag>/` |
| `view_projection_maps.py` | re-plot the saved maps without recomputing | `outputs/view_projection_maps_<tag>/` |
| `run_d2min_defect_comparison.py` | D²min vs defect clusters (plot) | `outputs/run_d2min_defect_comparison_<tag>/` |
| `run_d2min_hole_comparison.py` | D²min vs distance to holes (plot) | `outputs/run_d2min_hole_comparison_<tag>/` |
| `run_soft_mode_tls_pipeline.py` | soft modes (3D and per z-slice), TLS detection (two methods), soft vs TLS vs D²min, per-element statistics, soft atoms as sources of D²min, plots and animations | `outputs/run_soft_mode_tls_pipeline_<tag>/` |
| `run_pca_reliability.py` | split-half reliability of the PCA behind the soft modes: eigenvalues and softness map (see [5.1](#51-how-far-can-the-pca-be-trusted)) | `outputs/run_pca_reliability_<tag>/` |
| `run_pca_convergence.py` | autocorrelation of the PCA mode amplitudes, effective sample size, convergence of the PCA with the number of frames (see [5.2](#52-autocorrelation-effective-sample-size-and-convergence)) | `outputs/run_pca_convergence_<tag>/` |
| `run_local_pca.py` | moving-window (local) PCA next to the full-system PCA, with a shifted-column null (see [5.3](#53-local-moving-window-pca)) | `outputs/run_local_pca_<tag>/` |
| `test_pca_temporal_and_local.py` | synthetic-data checks of the two modules above (no trajectory needed) | — |
| `run_soft_tls_dmin_comparison.py` | soft spots vs TLS vs D²min | `outputs/run_soft_tls_dmin_comparison_<tag>/` |
| `build_holes_defects_animations.py` | hole (KDTree, FFT) and defect-cluster animations | `outputs/build_holes_defects_animations_<tag>/` |
| `build_d2min_animations.py` | 3D D²min animation | `outputs/build_d2min_animations_<tag>/` |
| `simulate_4dstem.py` | 4D-STEM simulation + virtual BF/DF images | `outputs/simulate_4dstem_<tag>/` (`4d_stem.zarr`) |
| `pypty_setup.py` | zarr → `.h5` for pypty (`glass_sem_env`) | `outputs/pypty_setup_<tag>/` |
| `pypty_reconstruct.py` | iterative reconstruction (`pypty` env), resumable | `outputs/pypty_reconstruct_<tag>/` |
| `pypty_comparison.py` | reconstruction vs ground truth | `outputs/pypty_comparison_<tag>/` |
| `train_gnn.py` | GNN displacement prediction | `outputs/train_gnn_<tag>/` |
| `analyze_mass_dependence.py`, `explore_modes_from_covariance.py` | numerical checks of soft-mode theory | `outputs/<script_name>_<tag>/` |
| `demo_holes_kdtree.py`, `demo_holes_fft.py`, `demo_graph_build.py`, `demo_soft_modes.py`, `demo_tls_detection.py` | quick demos of one library module | `outputs/<script_name>_<tag>/` |
| `param_sweep.sh` | sweep of 4D-STEM simulation parameters | `outputs/param_sweep_<tag>/` |
| `run_pipeline.sh` | runs the main stages in order | one folder per stage |
| `run_full_pipeline.py` | the whole analysis of the active dataset in one run (see [Whole pipeline](#whole-pipeline)) | `outputs/run_full_pipeline_<tag>/` |

All scripts are run from anywhere inside the project, e.g. `python scripts/run_defect_stats.py`.

---

## Analysis stages

### 1. Free volume (holes)

`holes/kdtree.py` builds a voxel grid, marks voxels farther than `R_CUT_VOID` from every atom as void and labels connected void regions (fast, direct geometric meaning). `holes/fft.py` convolves the atoms with element-specific spherical kernels via FFT and finds peaks in the inverted occupancy field. The two give complementary views of the same free volume. Quick looks: `scripts/demo_holes_kdtree.py`, `scripts/demo_holes_fft.py`.

### 2. Structural defects

`graph/defects.py` turns atoms into a graph (edges within the species-resolved cutoffs from `cutoffs.py`), compares each atom's coordination with the mean of its element and flags atoms that fall sufficiently far below it (`DEFECT_THRESHOLD`, `DEFECT_K` in `config.py`). Connected defective atoms form clusters that can be tracked over time. `python scripts/run_defect_stats.py`.

### 3. Non-affine dynamics (D²min)

`analysis/d2min/compute.py` implements the Falk–Langer local non-affine squared displacement between two frames of a purely thermal trajectory. `python scripts/run_d2min.py`, then the comparisons `run_d2min_defect_comparison.py` / `run_d2min_hole_comparison.py`.

*Drift of the whole cell.* `load_trajectory` (`data_io/trajectory.py`) measures the motion of the centre of mass from the coordinates alone, prints its size and direction and subtracts it from every frame before any analysis (`REMOVE_DRIFT`, `DRIFT_THRESHOLD_A` in `config.py`; a single loaded frame is returned as in the file).

*Edge effect of the mean structure.* D²min of frame *t* against the time-averaged structure is largest in the first and last frames even for a stationary trajectory: the average is built from the frames it is compared with, so a frame in the middle is pulled towards it by correlated neighbours on both sides and the end frames are not. `mean_reference_edge_profile` (`analysis/d2min/compute.py`) predicts this frame dependence from the bond displacements alone (stationary model; the autocovariance is fitted with the bias of the centring taken into account). `compute_d2min_edge_effect` / `print_d2min_edge_effect` (`analysis/d2min/comparison.py`) compare the prediction with the observed mean D²min per frame and report how much of the edge rise it covers, what is left (drift-like and symmetric residual) and the sampling noise; the comparison scripts and pipelines print this and save `d2min_edge_effect.png`. With `D2MIN_EDGE_CORRECTION = True` (`config.py`, with the other `D2MIN_EDGE_*` settings) the thermal baseline of every *excess* carries the predicted frame dependence (its time average is unchanged); raw D²min fields, histograms and animations are not touched.

### 4. Projection maps and cross-correlation

`python scripts/build_projection_maps.py` integrates holes and defect clusters over the trajectory, projects them on the xy plane, saves them (`outputs/build_projection_maps_<tag>/cumulative_*_map.npy`) and cross-correlates them. `scripts/view_projection_maps.py` reloads the saved maps. The abTEM virtual-detector image from step 5 is compared with the same maps by `analysis.projection_maps.compare_abtem_to_projection_maps`.

### 5. Soft modes and TLS

`analysis/soft_modes/` covers the quasi-harmonic soft-mode ("soft spot") analysis, two-level-system (TLS) detection by two independent methods, and their comparison with each other and with D²min.

* **Soft modes** (`modes.py`). PCA of the mass-weighted displacement matrix (frames × 3N coordinates, displacements from the time-averaged structure). The eigenvalue of a mode is the mean squared amplitude of the trajectory along it, so a **large eigenvalue = a soft mode**. The per-atom softness is `s_i = Σ_n λ_n p_{i,n}` over the `N_SOFT_MODES` softest modes (`p_{i,n}` = the share of mode n that sits on atom i; modes can be restricted to quasi-localized ones with `SOFT_MODE_PR_MAX`).
* **TLS, Method A** (`detect_tls_direct`, real space). An atom's position relative to the centroid of its own coordination cage is tested for hopping between two recurring positions (one vs two Gaussians by BIC, with an autocorrelation-corrected number of independent frames; thresholds `TLS_*` in `config.py`).
* **TLS, Method B** (`detect_tls_amplitude`, mode space). The amplitude distribution P(a_n) of each soft mode is tested for two peaks.
* **Comparisons** (`comparison.py`, `source.py`). Soft spots vs TLS; whether softness or TLS-ness predicts where D²min is high (ROC / AUC); whether soft atoms are *sources* of plastic activity (where D²min is elevated, and whether it rises there first), always against a thermal baseline and a null model that permutes the soft labels within (element, coordination number) groups.

`python scripts/run_soft_mode_tls_pipeline.py` runs everything below; the thresholds are in `config.py`.

| Stage | Main files in `outputs/run_soft_mode_tls_pipeline_<tag>/` |
| --- | --- |
| 1. 3D soft modes | `participation_spectrum_3d.png`, `participation_npart_3d.png` (n_part = PR·N of every full-system mode against mode index, with the shifted-column null `PCA_PARTICIPATION_N_NULL`; out of N atoms, not comparable with the local n_part out of n), `participation_npart_dip_amplitudes.png` and `participation_npart_dip_zoom.png` (deepest dip of that curve, `PCA_PARTICIPATION_DIP_*`: amplitudes of its modes, and the curve around it), `participation_per_mode_<element>.png`, `softness_map_3d_flat.png`, `softness_map_3d_pr_weighted.png` |
| 2. 2D per z-slice | `softness_map_2d_overview.png`, `softness_map_2d_overview_pr_weighted.png` |
| 3. TLS detection | `mode_amplitude_distributions_3d.png` (P(a_n) and a_n(t) of the softest modes), `example_tls_mode_amplitude.png` (only if Method B flags a mode); for every atom found by Method A, in `tls_candidates/`, `tls_candidate_atom_<i>_softest_modes.png` and `tls_candidate_atom_<i>_strongest_modes.png` |
| 4. Comparisons | `soft_vs_tls.png`, `roc_soft_vs_d2min.png`, `roc_tls_vs_d2min.png` |
| 5. Per-element statistics | `distribution_<field>_by_element_average.png` for `<field>` = `softness`, `softness_pr_weighted`, `d2min`; `d2min_softness_maps_side_by_side_3d.mp4` |
| 6. Soft atoms as sources | `d2min_by_soft_neighbours.png` |

The candidate grids of stage 3 have the same layout as the P(a_n) grid. The first panel is the atom's cage coordinate along the axis connecting the two Gaussians Method A found (what Method A actually tested), the second panel its direction of largest variance, and the remaining panels are covariance modes: the 10 softest ones, or the 10 that carry most of that atom's own motion (`mode_selection="softest"` / `"largest_swing"` in `candidate_diagnostics`; further selection rules are added in `MODE_SELECTORS` in `tls.py`). The candidate plots are produced for whatever Method A flags, so they work unchanged on another dataset.

#### 5.1 How far can the PCA be trusted?

The covariance matrix has 3N = 20250 rows but is estimated from about 100 frames, so it has at most T−1 non-zero eigenvalues, and the SVD returns those modes for *any* data, noise included. Each eigenvalue is measured on the same frames that were used to choose its mode, which inflates it (for pure noise by roughly the ratio 3N/T). `python scripts/run_pca_reliability.py` quantifies this with two split-half tests (first half of the frames against the second half):

1. **Eigenvalues.** Find the modes on one half, project the frames of the other half on them, and compare the mean squared amplitude there (the *held-out variance*) with the eigenvalue found on the first half. Their ratio, the *retained fraction*, is about 1 for a real mode and about T_half/3N for fitted noise. Chance level per mode: the same procedure on data in which every coordinate is shifted in time by its own random amount (independent coordinates, same variance and autocorrelation each).
2. **Softness map.** The whole soft-mode analysis is run on each half; the two per-atom softness maps are compared by Spearman rank correlation and by the overlap of their softest 5 % of atoms, against the same null and against the plain per-atom mean-square-displacement map (no PCA).

The definitions, the null model and the interpretation are written out in the header of `analysis/soft_modes/pca_reliability.py`. Both tests print a summary table and write `pca_reliability.png` and `softness_reproducibility.png` to `outputs/run_pca_reliability_<tag>/`; they take about a minute for 6750 atoms and 101 frames.

#### 5.2 Autocorrelation, effective sample size and convergence

`python scripts/run_pca_convergence.py` (parameters: `PCA_ACF_*`, `PCA_CONV_*` in `config.py`; definitions and limitations in the header of `analysis/soft_modes/pca_convergence.py`):

1. **ACF** of the leading mode amplitudes `a_n(t)` and of `a_n(t)²`. The eigenvalue is `mean(a_n²)`, so the statistical error of `λ_n` (for a fixed direction) is set by the ACF of `a_n²`, not of `a_n`; for a Gaussian amplitude `ρ_{a²}(k) = ρ_a(k)²`, drawn for comparison.
2. **T_eff = T / τ_int**, `τ_int = 1 + 2 Σ_{k≤W} ρ(k)`, with the truncation lag `W` from Sokal's automatic window (default), Geyer's monotone-pair rule or the first negative lag; the lag-one AR(1) estimate `T(1−φ)/(1+φ)` is given next to it. T_eff is capped at T, and an estimate is **flagged** (printed, open marker in the plot) when the window does not close, `τ < 1`, the ACF is oscillatory or has a negative lobe, `T < 20 τ`, or the relative error of `τ` (`≈ √(2(2W+1)/T)`, about 50 % for W = 5) exceeds 30 %. Do not use a flagged T_eff to rescale error bars.

   **The per-mode T_eff is biased low when P ≫ T.** With temporally correlated coordinates the leading PCA amplitudes are the smoothest temporal patterns (lag-one correlation ≈ 0.95 and a T_eff of 2–3 frames for coordinates whose true T_eff is 54), whether or not a collective mode exists. `PCA_ACF_N_NULL` shifted-column null runs (same per-coordinate autocorrelation, no collective modes) are therefore printed and drawn next to the observed values; an observed value inside the null range ("in null: yes") carries no information about the mode. The pooled T_eff (all coordinates) is not affected by the selection and is the better estimate of the number of independent frames of the data. AR(1) estimates below one independent frame are flagged `t_eff_below_1`.
3. **Convergence**: the PCA is repeated on the first 20, 40, 60, 80 and 101 frames. Eigenvalues are followed by *matched* mode, eigenvectors are compared by overlap with each reference mode matched to the segment mode of **maximum overlap** (not by index), and the leading M-dimensional eigenspaces are compared by `tr(P_ref P_L)/M` (principal angles), against the reference and against the next longer segment, with a shifted-column null.

**Limitation.** The segments are nested, so they are **not independent samples**: agreement between the 80- and 101-frame PCA is partly shared data, and the last point is 1 by construction. Convergence means "adding frames no longer changes the result", not "the result is correct"; a slow drift or aging transient would also converge. Independent evidence needs held-out frames (5.1) or a second trajectory.

#### 5.3 Local (moving-window) PCA

`python scripts/run_local_pca.py` (parameters: `LOCAL_PCA_*`; the full mathematics is in the header of `analysis/soft_modes/local_pca.py`). `LOCAL_PCA_WINDOW_MODE` selects the windows: `"neighborhood"` (default; a centre atom and its `LOCAL_PCA_WINDOW_SIZE − 1` nearest neighbours by minimum-image distance between the time-averaged positions, every `LOCAL_PCA_STEP`-th atom a centre; orthorhombic periodic cell) or `"index"` (atoms `1–15`, `2–16`, `3–17`, …). The covariance matrix of every window is built from the same mass-weighted, unwrapped displacements from the time-averaged structure and fully diagonalised; eigenvalues, eigenvectors and participation ratios of every window are stored (`local_pca.npz`, with the centre atoms and their positions for spatial maps). It is independent of the TLS detection. Any list of equally sized atom-index arrays can also be passed as windows.

Plots: local eigenvalue spectra as a heatmap along the atom index (`local_pca_spectra.png`), participation ratios (`local_pca_participation.png`), local vs full-system eigenvalues, normalised overlaps with the global modes restricted to the window, and leading-eigenspace overlaps (`local_pca_vs_global.png`), and whether the same local modes are found in overlapping windows (`local_pca_consistency.png`): for neighbourhood windows the partner of a window is its `j`-th nearest window centre, and panel (c) counts in how many of the nearest windows a mode is found again; for index windows it is window `w + j` and the chain length of consecutive windows. Every number is shown against a shifted-column null. The x axis of panels (a) and (b) is the share of atoms common to both windows, rising from 0 (nothing shared) to 1 (identical windows). Every window pair of every compared offset is put in the bin of its exact number `c` of common atoms (`c = 1 ... window size - 1`, share `c / window size`), so the points reach as close to 0 and 1 as there are window pairs in the data; at `c = window size` the windows are identical and at 0 nothing is compared. The compared offsets, eigenspace dimensions and shares are not listed by hand: eigenspace dimensions M = 1, 2, ... up to `LOCAL_PCA_SUBSPACE_DIMS_FRACTION` (10 %) of the dimensions of the local eigenspace (3 x atoms per window) rounded to the nearest whole number, or `LOCAL_PCA_SUBSPACE_DIMS_MAX` (15), whichever is smaller; offsets j = 1, 2, ... up to `LOCAL_PCA_CONSISTENCY_OFFSETS_FRACTION` (33 %) of the atoms per window, rounded, or `LOCAL_PCA_CONSISTENCY_OFFSETS_MAX` (15), whichever is smaller; and `LOCAL_PCA_CONSISTENCY_SHARES = "all"` targets every possible share 1/n, 2/n, ..., (n-1)/n, adding for each the smallest offset that reaches it (`share_profile`, `offsets_for_shares`) so that windows that barely overlap are compared at all (`auto_subspace_dims`, `auto_offsets`, `all_shares` in `local_pca.py`). Panel (a) averages the matched overlap of a mode over all window pairs with `c` common atoms, each pair weighted by the share of the mode's norm that lies on the shared atoms (no threshold, no minimum number of windows: a curve exists wherever such pairs exist; `plot_local_consistency(min_windows=...)` can require more). The same quantities for all local modes (a) and all eigenspace sizes M (b) are in `local_pca_consistency_landscapes.html`, an interactive page (`plot_local_consistency_landscapes`; needs `plotly`): click, hold and drag to rotate freely, scroll to zoom, hover to read values (x = mode index or M, y = share of common atoms rising from 0 to 1, height and colour = overlap, grey surface = null upper quantile, purple lines = dip modes). Panel (c) searches the `LOCAL_PCA_TRACK_MAX_RANK` nearest windows and has a linear axis.

**Dips of the participation curve.** The median `n_part(n)` over windows (right panel of `local_pca_participation.png`) is searched for local minima (`detect_participation_dips`; `LOCAL_PCA_DIP_PROMINENCE` in effective atoms, `LOCAL_PCA_DIP_REL_HEIGHT`, `LOCAL_PCA_DIP_SEARCH`; no mode index is set by hand). The prominence of a dip is its drop to the lower of its two shoulders, its depth the drop below the modes just outside it; modes within `REL_HEIGHT x prominence` of the minimum and adjacent to it belong to the same dip (flat bottoms, neighbouring modes); mode 0 is a minimum if the curve rises from it; the last mode cannot be one. Detected modes are drawn in purple in every plot with the local mode index on an axis, are always included in the comparison with the global modes, the consistency analysis and the tracking (also beyond `LOCAL_PCA_N_COMPARE_MODES`, in the null runs too), and are saved in `local_pca.npz` (`dips/*`). `analysis/soft_modes/local_pca_dips.py` then looks at these modes in three representative windows each (low / median / high `n_part` of the mode): `local_pca_dip_amplitudes.png` (P(a_n/σ_n) with the N(0,1) reference, via `plot_mode_amplitude_grid`), `local_pca_dip_eigenvectors.png` (real-space eigenvectors, mass weighting undone, norm share per atom, element) and `local_pca_dip_atoms.csv` (dominant atoms: norm fraction, element, coordination, species of the neighbours, nearest-neighbour distance). For the first and the deepest dip, `local_pca_dip_atoms/` holds the softest and strongest modes of every participating atom (`LOCAL_PCA_DIP_ATOM_*`); `local_pca_dip_low_windows.png` shows, for the largest dip below mode `LOCAL_PCA_SOFT_DIP_MAX_MODE`, that mode's amplitude in the most two-peaked of the windows in the lowest 5 % of `n_part` (one page, `LOCAL_PCA_LOW_WINDOWS_*`). The representative windows illustrate the spread; they are not a random sample, and the coordination numbers use the cutoffs of `cutoffs.py` on the time-averaged structure.

**Observed and null are aggregated alike.** The blue curves are medians over windows; the null band is the median to the upper quantile over null runs of the same window median (`summarize_median`, `null/window_median/*`), not of a window mean. The null band is the run-to-run spread of a statistic averaged over thousands of windows, so it is much narrower than the 5-95 % spread between windows; the printout lists both widths, and the plots draw it above the blue band at its true width. **A band whose largest width on the finished figure is below the width of a normal line (matplotlib's `lines.linewidth`, 1.5 pt) is not drawn**, nor is its dashed upper boundary, and its legend entries are removed, so the legends name exactly what is drawn (`_band_fill`, `_band_span`, `_prune_thin_bands` in `visualization/plot.py`; this applies to every band, also to future ones drawn with these helpers).

**Spatial order of the heat maps.** For neighbourhood windows the columns of the heat maps (`local_pca_spectra.png` a, b; `local_pca_participation.png` a) are the windows sorted by the position of their centre atom along a Hilbert space-filling curve through the periodic box (`spatial_window_order`; columns = rank, not a length), so neighbouring columns are neighbouring windows; the atom-index order was unrelated to space (the run prints the median distance between the centres of adjacent columns in both orders). The curve cuts the box into cells and is not periodic, so windows that are close across a cell face or the periodic boundary can be far apart on the axis. Index windows keep the atom-index axis.

**What the mathematics says.** Because the frames, the mean and the mass weights are the same, the window covariance `C_w` is a principal submatrix of the full covariance `C`. Hence (verified in `scripts/test_pca_temporal_and_local.py`): local eigenvalues interlace the global ones (`λ^w_n ≤ λ_n` for any data, so a ratio below 1 is not a result); `Σ_n λ^w_n` is the sum of the window's coordinate variances; and each local eigenvalue is the exact mixture `λ^w_n = Σ_m λ_m |g_m|² O_nm²` of the global modes restricted to the window (`g_m`, normalised overlap `O_nm` of local mode n with `g_m`).

**Numerical resolution is not statistical accuracy.** With 45 coordinates and 101 frames `C_w` has full rank and is diagonalised exactly — no rank deficiency, unlike the 20250-coordinate global matrix. But it is estimated from the same autocorrelated 101 frames (T_eff < T): even for uncorrelated unit-variance noise the sample eigenvalues of 45 coordinates from 101 samples spread over 0.11…2.8, and from T_eff ≈ 20 samples over 0…6. All windows use the same frames and overlapping windows share atoms, so they are neither independent datasets nor independent evidence; at most `N/n` disjoint windows exist, and they are coupled through the global modes. The local analysis uses no information that is not in the full covariance matrix; it asks a different question (the fluctuations of this atom group as a marginal) with a better-conditioned eigenproblem.

**What can be concluded:** which global modes make up the fluctuations of an atom group and by how much; whether a local mode or leading local eigenspace is reproduced by the restricted global modes beyond the null; whether the local spectrum departs from the sampling-noise range; whether a local mode survives shifting the window by a few atoms (robustness against the window boundary, not against sampling). **What cannot:** that a local mode is a global mode or a confirmation of one (a restricted global mode is an eigenvector of `C_w` only if the rest of the system does not feed the window); significance from the number of windows; spatial locality for atom-index windows unless the atom numbering follows space (the script prints the windows' radius of gyration against random groups); that the leading local modes of a compact cluster are "local": they are expected to be largely near-uniform motion of the whole cluster, i.e. restrictions of long-wavelength global modes, so a high overlap with the global modes is the default outcome and has to be judged against the null; the neighbour lists are fixed for the whole trajectory, atoms that leave a cluster during the run stay in it; anything about the true dynamics without held-out frames or a second trajectory.

### 6. 4D-STEM simulation

```bash
python scripts/simulate_4dstem.py          # locally (memory heavy, see the WSL2 note)
sbatch slurm/run_simulate.sh               # on the cluster
```

abTEM `GridScan` with a `PixelatedDetector`; the dataset is saved as `outputs/simulate_4dstem_<tag>/4d_stem.zarr`. To look at an existing dataset without rerunning:

```python
import abtem
from visualization.plot import plot_average_diffraction

dp = abtem.from_zarr("outputs/simulate_4dstem_zr50cu50_sim/4d_stem.zarr")   # <tag> of the dataset
plot_average_diffraction(dp, blocked=True)      # saved to outputs/<your script>_<tag>/ by default
```

### 7. Ptychographic reconstruction

```text
outputs/simulate_4dstem_<tag>/4d_stem.zarr
        │  scripts/pypty_setup.py        (glass_sem_env)
        ▼
outputs/pypty_setup_<tag>/4d_stem.h5 + scan_metadata.json
        │  scripts/pypty_reconstruct.py  (pypty env)
        ▼
outputs/pypty_reconstruct_<tag>/   (co.npy object, cp.npy probe, cg.npy positions, loss.csv, …)
        │  scripts/pypty_comparison.py   (glass_sem_env)
        ▼
outputs/pypty_comparison_<tag>/    (comparison with the MD ground truth)
```

Both pypty scripts import only `config`, so they run in the `pypty` env without the editable install. The reconstruction writes a checkpoint every epoch; if the job is killed or hits its time limit, run it again and it resumes from the last saved epoch.

---

## Outputs

* Every script writes into `outputs/<script_name>_<tag>/` (the name of the script file without extension, then the name of the dataset it works on, `config.py`) and nowhere else. The folder is created on demand and removed again when empty. `scripts/generate_md.py` uses the dataset `MD_DATASET`, not `ACTIVE_DATASET`.
* Code that is not a script (`python -c …`, `python -`, a REPL, a notebook) writes to `outputs/miscellaneous_<tag>/`.
* A script reads the results of earlier stages from *their* folders of the same dataset (for example `pypty_setup.py` reads `outputs/simulate_4dstem_<tag>/4d_stem.zarr`, built with `config.output_folder()`).
* Shell scripts that feed Python through a heredoc (such as `param_sweep.sh`) pick their folder with `export GLASS_OUTPUT_NAME=<name>`.
* Plot functions default to `save_path=None`, which means "`<OUTPUT_DIR>/<default file name>`". Pass `save_path=` to write somewhere else.
* `outputs/miscellaneous_<tag>/` is also the place for old results worth keeping that belong to no script. Any other folder under `outputs/` that is not `<script name>_<tag>` of a file in `scripts/` is stale and can be deleted.

To add a new analysis: put the computation in the appropriate package, the plotting in `visualization/plot.py`, and write a small entry point `scripts/<name>.py`. Its results will appear in `outputs/<name>_<tag>/` automatically.

---

## Running on the cluster

Long calculations go through SLURM, not a foreground SSH session. **Submit from the project root** (the scripts source `slurm/_gpu_guard.sh` relative to it).

```bash
sbatch slurm/run_md.sh                                     # melt-quench MD (writes the dump to data/)
sbatch slurm/run_simulate.sh                               # 4D-STEM simulation
sbatch --dependency=afterok:<SIMULATE_JOBID> slurm/run_pypty.sh   # pypty setup + reconstruction
squeue -u $USER
scontrol show job <JOBID>
```

`run_pypty.sh` needs the simulation's output, so chain it with `--dependency=afterok`. Both scripts check GPU memory at start-up (`slurm/_gpu_guard.sh`); if the node's GPU is too full they exclude that node and requeue themselves. Logs are written to `outputs/slurm/slurm_*_<jobid>.out/.err` (gitignored). Slurm does not create that folder, and a job whose log folder is missing fails at start without a log: `mkdir -p outputs/slurm` once after a fresh clone. The reconstruction is expected to run for days, so `run_pypty.sh` uses the `defq` partition (7-day limit).

Do not `git pull` on the cluster while a job is running: the job reads and writes files under `outputs/`.

---

## WSL2 memory requirement

The 4D-STEM simulation can need a lot of RAM. Under WSL2, raise the allocation in `C:\Users\<username>\.wslconfig`:

```ini
[wsl2]
memory=12GB
```

then run `wsl --shutdown` from PowerShell.

---

## Physical assumptions

* **Cell size.** The MD cell is about 49 × 49 × 49 Å (≈ 5 nm), much thinner than a TEM lamella, so the simulated diffuse scattering is weak. The diffraction workflow can repeat the cell along `z` (`atoms.repeat((1, 1, 4))`), which assumes periodicity.
* **Atomic radii.** Not set by hand: `cutoffs.py` fits one radius per element (least squares, `utils.fit_species_radii`) to the first peaks of all partial g(r)s of the active dataset, r_i + r_j ≈ d_ij (like pairs: 2 r_i = d_ii). They are the sphere radii of the FFT hole finder (`cutoffs.TYPE_TO_RADIUS`, keyed by LAMMPS type) and change with the dataset's g(r) and `peak_search_window`. For an oxide the like-pair peaks (e.g. Al–Al) are cation–cation distances, so the fitted radii need not match ionic radii.
* **Free volume vs defects.** They are treated as related but distinct descriptors; the cross-correlation analysis is meant to measure their relation, not assume it.
* **Few frames for the PCA.** The soft-mode analysis decomposes a 3N × 3N covariance matrix estimated from about 100 frames, so only the strongest modes can be resolved and the eigenvalues are inflated. Run `scripts/run_pca_reliability.py` before interpreting individual modes or the softness map.
* **Unwrapped positions.** The LAMMPS dumps re-wrap coordinates into the cell every frame; displacement-based analyses (D²min, soft modes) use `utils.unwrap_positions` to remove periodic jumps.

---

## Dependencies

ASE, NumPy, SciPy, Matplotlib, PyTorch, PyTorch Geometric, [abTEM](https://abtem.readthedocs.io/), h5py, zarr (full pinned list: `requirements.txt`). Ptychographic reconstruction additionally needs `pypty` (Anton Gladyshev's ptychography library) in its own `pypty` conda environment (installed under `external/pypty`, gitignored).

---

## Reproducibility

1. Use the pinned environment (`requirements.txt`).
2. Keep the input trajectory unchanged.
3. Change parameters only in `config.py`, and record its values with the run.
4. Record the git commit used for an analysis.
5. Treat the SLURM scripts as part of the configuration; they define the requested resources.
6. Don't edit generated files by hand; regenerate them.

---

## Project status

Research code under active development. Some modules are experimental (the GNN workflow, soft-mode/TLS thresholds), the simulation parameters need further validation, and exploratory code lives in `scratch/` (gitignored, not part of the pipeline). No licence has been chosen yet; add one and citation information before releasing the code publicly.