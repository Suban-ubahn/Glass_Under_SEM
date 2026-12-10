# =============================================================
# analysis/soft_modes/tls.py — two-level-system (TLS) detection
#
# Two independent methods, matching your professor's email:
#
#   Method A ("direct", detect_tls_direct*): purely structural/
#     real-space. Tracks each atom's position relative to the
#     centroid of its own local coordination shell (its "cage") and
#     tests whether that relative position hops between two discrete,
#     recurring configurations — "structures/neighbourhoods ... that
#     jump between 2 configurations". Independent of soft_modes.py.
#
#   Method B ("amplitude", detect_tls_amplitude): mode-based. Takes
#     the softest/most localized modes already identified by
#     soft_modes.py and tests whether each mode's own amplitude time
#     series a_n(t) is Gaussian (single peak, an ordinary — if soft —
#     vibration) or bimodal (two peaks, a genuine double well) —
#     "a typical [oscillator] distribution would have just one peak
#     ... a TLS one would have two".
#
# Why two different methods, and why Method B needs more than
# soft_modes.py alone: the covariance/participation-ratio analysis in
# soft_modes.py is a purely SECOND-MOMENT method (it only ever sees
# <a_n^2>), so it is structurally blind to well SHAPE — a wide single
# well and a symmetric double well with matching variance give
# IDENTICAL covariance eigenvalues. soft_modes.py can tell you WHERE
# the softest, most localized motion is; only looking at the actual
# distribution P(a_n) (Method B) — or the real-space switching
# pattern directly (Method A) — can tell you whether that motion is
# single- or double-welled, i.e. whether it's a soft spot or a TLS.
#
# Both methods share the same underlying statistical test
# (bimodality_test_batch, via a small dependency-free EM fit in C,
# ckernels — this project's requirements.txt has no scikit-learn), applied
# either to per-atom cage coordinates (Method A) or per-mode
# amplitudes (Method B).
# =============================================================
 
import numpy as np

from ckernels import em_two_gaussians
from config import TLS_FIT_WORKERS, TLS_MAX_PARTICIPATION_RATIO
from cutoffs import CUTOFF_DICT
 
 
# ------------------------------------------------------------
# Shared statistics: vectorized 1-vs-2-component Gaussian test
# ------------------------------------------------------------
 
def _batched_one_component_bic(X):
    """
    Closed-form single isotropic-Gaussian fit + BIC, for M items each
    with their own (T, D) sample. X : (M, T, D).
    """
    X = np.asarray(X, dtype=float)
    M, T, D = X.shape
    mean = X.mean(axis=1)                                        # (M, D)
    diff = X - mean[:, None, :]
    sigma2 = np.maximum(np.sum(diff ** 2, axis=(1, 2)) / (T * D), 1e-12)
    loglik = (-0.5 * T * D * np.log(2 * np.pi * sigma2)
              - 0.5 * np.sum(diff ** 2, axis=(1, 2)) / sigma2)
    n_params = D + 1                                              # mean (D) + 1 sigma
    bic = n_params * np.log(T) - 2 * loglik
    return {"mean": mean, "sigma": np.sqrt(sigma2), "loglik": loglik, "bic": bic}
 
 
def _batched_two_component_gmm(X, n_iter=100, seed=0, sigma_floor_frac=1e-3):
    """
    EM fit of a 2-component isotropic Gaussian mixture, fit
    independently for M items (atoms or modes) that each carry their
    own (T, D) time series — no sklearn dependency (not in this
    project's requirements.txt). The starting values are computed here
    for all items at once; the EM iterations run in C (ckernels), the
    items divided among config.TLS_FIT_WORKERS threads.
 
    Parameters
    ----------
    X : (M, T, D) array
 
    Returns
    -------
    dict of per-item arrays: means (M,2,D), sigmas (M,2),
    weights (M,2), labels (M,T) int (hard assignment via max
    responsibility), loglik (M,), bic (M,)
    """
    X = np.asarray(X, dtype=float)
    M, T, D = X.shape
 
    # --- init: split along the (per-item) top principal axis ---
    Xc = X - X.mean(axis=1, keepdims=True)
    if D > 1:
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)         # Vt: (M, K, D)
        top = Vt[:, 0, :]                                          # (M, D)
        proj = np.einsum("mtd,md->mt", Xc, top)                    # (M, T)
    else:
        proj = Xc[..., 0]                                          # (M, T)
 
    med = np.median(proj, axis=1, keepdims=True)
    lo_mask = proj < med                                           # (M, T)
 
    def masked_mean(mask):
        cnt = mask.sum(axis=1, keepdims=True).clip(min=1)
        return (mask[..., None] * X).sum(axis=1) / cnt              # (M, D)
 
    means = np.stack([masked_mean(lo_mask), masked_mean(~lo_mask)], axis=1)   # (M,2,D)
 
    overall_std = X.std(axis=(1, 2)) + 1e-12                        # (M,)
    sigma_floor = sigma_floor_frac * overall_std
    sigmas = np.stack([overall_std, overall_std], axis=1)           # (M,2)
    weights = np.full((M, 2), 0.5)
 
    # --- EM iterations (C) ---
    means, sigmas, weights, loglik, labels = em_two_gaussians(
        X, means, sigmas, weights, sigma_floor, n_iter, workers=TLS_FIT_WORKERS,
    )                                                                # labels (M, T)
    n_params = 2 * (D + 1) + 1                                       # 2 means(D) + 2 sigmas + 1 free weight
    bic = n_params * np.log(T) - 2 * loglik
 
    return {
        "means": means, "sigmas": sigmas, "weights": weights,
        "labels": labels, "loglik": loglik, "bic": bic,
    }
 
 
def _effective_sample_size(X, floor=5.0):
    """
    Estimate each item's EFFECTIVE sample size from the lag-1
    autocorrelation of its dominant fluctuation direction.
 
    This matters because consecutive MD frames are correlated (smooth
    motion, not independent draws) — using the raw frame count T as
    the BIC's sample size systematically OVERSTATES the independent
    evidence for the more complex (2-component) model, since BIC's
    derivation assumes i.i.d. samples. On this project's own
    trj.zr50cu50_6750_vib (101 highly-autocorrelated frames), skipping
    this correction flagged the large majority of atoms as "TLS" —
    almost certainly mostly false positives from overfitting a short,
    smooth time series, not genuine bistability.
 
    Standard AR(1)-style correction: T_eff = T * (1-rho)/(1+rho),
    rho = lag-1 autocorrelation of the top-principal-axis projection.
    Clipped so the penalty never gets WEAKER than using the true T
    (rho<0 -> rho=0) and never collapses to near-zero for a very
    smooth/slow series (floored at `floor` samples).
 
    X : (M, T, D) array
    Returns T_eff : (M,) array
    """
    X = np.asarray(X, dtype=float)
    M, T, D = X.shape
    Xc = X - X.mean(axis=1, keepdims=True)
    if D > 1:
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        top = Vt[:, 0, :]
        proj = np.einsum("mtd,md->mt", Xc, top)
    else:
        proj = Xc[..., 0]
 
    x0, x1 = proj[:, :-1], proj[:, 1:]
    num = np.sum(x0 * x1, axis=1)
    den = np.sqrt(np.sum(x0 ** 2, axis=1) * np.sum(x1 ** 2, axis=1)) + 1e-300
    rho = np.clip(num / den, 0.0, 0.98)
 
    T_eff = T * (1 - rho) / (1 + rho)
    return np.maximum(T_eff, floor)
 
 
def bimodality_test_batch(X, delta_bic_threshold=6.0, separation_threshold=1.5,
                           min_weight_fraction=0.15, min_switches=2,
                           n_iter=100, seed=0, autocorrelation_correction=True):
    """
    Vectorized bimodality test over M items (atoms or modes) at once.
    Fits 1- vs 2-component isotropic Gaussians to each item's (T, D)
    sample and combines THREE independent criteria into `is_tls`, so
    a single coincidence (e.g. one outlier frame) doesn't trip a
    false positive:
 
      1. delta_bic = BIC(1-component) - BIC(2-component) > threshold.
         Kass & Raftery's rule of thumb: >6 is "strong evidence",
         >10 is "very strong" (default here: 6). By default (see
         `autocorrelation_correction`), the BIC's sample-size penalty
         uses an AUTOCORRELATION-CORRECTED effective T (see
         _effective_sample_size()), not the raw frame count — MD
         frames are not independent samples, and using the raw count
         badly inflates apparent evidence for bimodality on a short,
         smooth trajectory.
      2. separation = |mean1-mean2| / mean(sigma1,sigma2) > threshold.
         The physical distance between the two wells must exceed
         their own thermal in-well spread — this is precisely
         "bimodal rather than Gaussian".
      3. n_switches >= min_switches: at least one full A->B->A round
         trip is required, so a one-off PERMANENT local
         rearrangement (i.e. a D^2_min event) is not mistaken for a
         two-level system that keeps hopping.
 
    Parameters
    ----------
    X : (M, T, D) array
    autocorrelation_correction : bool — set False to use the raw
        frame count for the BIC penalty instead (matches a naive i.i.d.
        BIC; NOT recommended for a short/smooth trajectory, but useful
        to compare against).
 
    Returns
    -------
    dict of per-item (M,) / (M,2) / (M,T) arrays: delta_bic,
    separation, n_switches, min_weight, is_tls (bool), t_eff (the
    effective sample size actually used for the BIC penalty), plus
    the raw 2-component fit (means, sigmas, weights, labels).
    """
    M, T, D = np.asarray(X).shape
    fit1 = _batched_one_component_bic(X)
    fit2 = _batched_two_component_gmm(X, n_iter=n_iter, seed=seed)
 
    t_for_bic = _effective_sample_size(X) if autocorrelation_correction else np.full(M, float(T))
    # Rescale the log-likelihoods themselves by T_eff/T, not just the
    # BIC penalty term. Both the apparent penalty AND the apparent
    # likelihood improvement from adding a second component are
    # inflated by treating T autocorrelated frames as T independent
    # samples -- correcting only the ln(T) penalty term (leaving the
    # inflated log-likelihood untouched) perversely makes a short,
    # smooth trajectory look like STRONGER evidence for bimodality,
    # not weaker. Scaling both consistently is equivalent to asking
    # "if we'd only seen T_eff truly independent samples with this
    # same average per-frame fit quality, how much evidence would
    # that be?"
    scale = t_for_bic / T
    loglik1 = fit1["loglik"] * scale
    loglik2 = fit2["loglik"] * scale
 
    n_params_1 = D + 1
    n_params_2 = 2 * (D + 1) + 1
    bic1 = n_params_1 * np.log(t_for_bic) - 2 * loglik1
    bic2 = n_params_2 * np.log(t_for_bic) - 2 * loglik2
    delta_bic = bic1 - bic2
 
    sep = (np.linalg.norm(fit2["means"][:, 0] - fit2["means"][:, 1], axis=1)
           / (0.5 * (fit2["sigmas"][:, 0] + fit2["sigmas"][:, 1]) + 1e-12))
    labels = fit2["labels"]
    n_switches = np.sum(labels[:, 1:] != labels[:, :-1], axis=1)
    min_weight = fit2["weights"].min(axis=1)
 
    is_tls = (
        (delta_bic > delta_bic_threshold)
        & (sep > separation_threshold)
        & (n_switches >= min_switches)
        & (min_weight > min_weight_fraction)
    )
 
    return {
        "delta_bic": delta_bic, "separation": sep,
        "n_switches": n_switches, "min_weight": min_weight, "t_eff": t_for_bic,
        "is_tls": is_tls, "labels": labels,
        "means": fit2["means"], "sigmas": fit2["sigmas"], "weights": fit2["weights"],
    }
 
 
def bimodality_coefficient(x):
    """
    Cheap secondary/diagnostic bimodality check (the standard
    SAS-style sample bimodality coefficient):
 
        BC = (skew^2 + 1) / (excess_kurtosis + 3*(n-1)^2/((n-2)*(n-3)))
 
    BC > 5/9 (~0.555, the value for a uniform distribution) is the
    conventional rule-of-thumb evidence for bimodality. This is a
    pure distribution-shape statistic — no mixture model fit needed —
    reported alongside bimodality_test_batch()'s result as a
    complementary diagnostic; it does NOT gate `is_tls` above.
    """
    from scipy.stats import skew, kurtosis
    x = np.asarray(x).ravel()
    n = len(x)
    if n <= 3:
        return np.nan
    g = skew(x, bias=False)
    k = kurtosis(x, fisher=True, bias=False)   # excess kurtosis (normal = 0)
    correction = 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return (g ** 2 + 1) / (k + correction)
 
 
# ------------------------------------------------------------
# Method A: direct / structural (local-cage bistability)
# ------------------------------------------------------------
 
def local_cage_series(trajectory, atom_indices=None, cutoff=CUTOFF_DICT,
                       reference_frame=0, n_dim=3, min_neighbors=4):
    """
    For each requested atom, build the time series of its position
    relative to the centroid of its own (fixed-topology) coordination
    shell — "where does this atom sit relative to its cage", the
    coordinate a genuine local double-well TLS should flip back and
    forth in.
 
    Uses the same fixed-neighbor-list + fresh-PBC-per-frame
    convention as dynamics.flow_units.compute_d2min (topology from
    one reference frame, but a minimum-image reduction recomputed
    every frame), for the same reason: this project's LAMMPS dumps
    re-wrap coordinates into the primary cell every frame, so a naive
    fixed periodic shift would register spurious jumps.
 
    Because the fixed neighbor set for atom i is {j}, and its
    PBC-correct current bond vectors are r_ij(t), the atom's position
    relative to its cage centroid works out to simply
    -mean_j(r_ij(t)) — zero for a perfectly symmetric cage, non-zero
    when the atom sits off-center in its shell.
 
    Parameters
    ----------
    n_dim : 2 or 3 — 2 keeps only x, y (for analysis restricted to a
        z-slice, matching soft_modes.py's 2D analysis); 3 keeps the
        full 3D relative vector.
 
    Returns
    -------
    series : (M, T, n_dim) array
    used_atom_indices : (M,) array — the subset of atom_indices that
        had >= min_neighbors at the reference frame (same order as
        series' first axis)
    """
    from ase.neighborlist import neighbor_list
 
    n_atoms = len(trajectory[0])
    if atom_indices is None:
        atom_indices = np.arange(n_atoms)
    atom_indices = np.asarray(atom_indices)
 
    atoms_ref = trajectory[reference_frame]
    i_idx, j_idx, S = neighbor_list("ijS", atoms_ref, cutoff)
 
    want = np.zeros(n_atoms, dtype=bool)
    want[atom_indices] = True
    keep = want[i_idx]
    i_idx, j_idx = i_idx[keep], j_idx[keep]
 
    degree = np.bincount(i_idx, minlength=n_atoms)
    used_atom_indices = atom_indices[degree[atom_indices] >= min_neighbors]
 
    row_of = np.full(n_atoms, -1, dtype=int)
    row_of[used_atom_indices] = np.arange(len(used_atom_indices))
    edge_keep = row_of[i_idx] >= 0
    i_idx, j_idx = i_idx[edge_keep], j_idx[edge_keep]
    rows = row_of[i_idx]
 
    T = len(trajectory)
    M = len(used_atom_indices)
    counts = np.bincount(rows, minlength=M).astype(float)

    # one frame at a time: apart from the result, the memory needed does not grow with T
    series = np.empty((T, M, n_dim))
    for t, atoms in enumerate(trajectory):
        positions, box = atoms.positions, np.diag(atoms.cell.array)
        raw = positions[j_idx] - positions[i_idx]                        # (E, 3)
        r = raw - box * np.round(raw / box)
        for d in range(n_dim):                                           # sum over each atom's own bonds
            series[t, :, d] = -(np.bincount(rows, weights=r[:, d], minlength=M) / counts)
    series = np.transpose(series, (1, 0, 2))                            # (M, T, n_dim)

    return series, used_atom_indices
 
 
def detect_tls_direct(trajectory, atom_indices=None, cutoff=CUTOFF_DICT,
                       reference_frame=0, n_dim=3, min_neighbors=4,
                       delta_bic_threshold=6.0, separation_threshold=1.5,
                       min_weight_fraction=0.15, min_switches=2,
                       n_iter=100, seed=0):
    """
    Method A ("direct"): flag atoms whose position relative to their
    own local coordination cage hops between two discrete, recurring
    configurations — your professor's "jumping between two
    configurations, statistics more bivariate than Gaussian".
 
    Purely structural/real-space; independent of soft_modes.py (see
    detect_tls_amplitude() for the mode-based alternative) — that
    independence is exactly what lets you cross-check one against the
    other, rather than getting the same answer twice under two names.
 
    Tip: running this on all N atoms works, but is wasteful — most
    atoms are just doing ordinary single-well vibration. Cheaper and
    arguably more meaningful to pass atom_indices=<top candidates by
    soft_modes.atom_softness_scores> and only test the ones already
    flagged as soft/localized.
 
    Returns
    -------
    dict with:
      "atom_indices" : (M,) the subset actually analyzed
      "is_tls"       : (N,) bool, False everywhere not analyzed
      "delta_bic"    : (N,) float, NaN everywhere not analyzed
      "separation", "n_switches", "min_weight" : (M,) arrays, in the
          same order as "atom_indices" (not full-length — see below)
      "series"       : (M, T, n_dim) the underlying cage-position
          time series (for plotting with
          visualization.plot.plot_mode_amplitude_distribution)
    """
    series, used_idx = local_cage_series(
        trajectory, atom_indices=atom_indices, cutoff=cutoff,
        reference_frame=reference_frame, n_dim=n_dim, min_neighbors=min_neighbors,
    )
    stats = bimodality_test_batch(
        series, delta_bic_threshold=delta_bic_threshold,
        separation_threshold=separation_threshold,
        min_weight_fraction=min_weight_fraction, min_switches=min_switches,
        n_iter=n_iter, seed=seed,
    )
 
    n_atoms = len(trajectory[0])
    is_tls_full = np.zeros(n_atoms, dtype=bool)
    delta_bic_full = np.full(n_atoms, np.nan)
    is_tls_full[used_idx] = stats["is_tls"]
    delta_bic_full[used_idx] = stats["delta_bic"]
 
    return {
        "atom_indices": used_idx,
        "is_tls": is_tls_full,
        "delta_bic": delta_bic_full,
        "separation": stats["separation"],
        "n_switches": stats["n_switches"],
        "min_weight": stats["min_weight"],
        "t_eff": stats["t_eff"],
        "means": stats["means"], "sigmas": stats["sigmas"], "weights": stats["weights"],
        "labels": stats["labels"],
        "series": series,
    }
 
 
def detect_tls_direct_2d_slices(trajectory, n_slices=10, cutoff=CUTOFF_DICT,
                                 reference_frame=0, min_neighbors=4,
                                 min_atoms_per_slice=8, **kwargs):
    """
    Runs detect_tls_direct() independently within each of n_slices
    equally-spaced z-slabs — the SAME slicing as
    soft_modes.soft_mode_analysis_2d_slices() (both call
    soft_modes.assign_z_slices() with the same n_slices), so slice
    s's atoms line up exactly between the two analyses — using only
    the in-plane (x, y) cage-relative displacement (n_dim=2).
 
    Extra **kwargs are forwarded to detect_tls_direct() (e.g.
    delta_bic_threshold, min_switches, ...).
    """
    from analysis.soft_modes.modes import assign_z_slices
 
    mean_pos = sum(a.positions for a in trajectory) / len(trajectory)   # (N, 3), no (T, N, 3) array
    slice_idx, z_edges = assign_z_slices(mean_pos[:, 2], n_slices=n_slices)
 
    slices = []
    for s in range(n_slices):
        idx = np.where(slice_idx == s)[0]
        if len(idx) < min_atoms_per_slice:
            slices.append(None)
            continue
        result = detect_tls_direct(
            trajectory, atom_indices=idx, cutoff=cutoff,
            reference_frame=reference_frame, n_dim=2,
            min_neighbors=min_neighbors, **kwargs,
        )
        result["z_range"] = (z_edges[s], z_edges[s + 1])
        slices.append(result)
 
    return {"slices": slices, "slice_idx": slice_idx, "z_edges": z_edges}
 
 
# ------------------------------------------------------------
# Method B: mode-amplitude bimodality (P(a_n))
# ------------------------------------------------------------
 
def detect_tls_amplitude(mode_result, delta_bic_threshold=6.0,
                          separation_threshold=1.5, min_weight_fraction=0.15,
                          min_switches=2, n_check_modes=None, n_iter=100, seed=0,
                          max_participation_ratio=TLS_MAX_PARTICIPATION_RATIO):
    """
    Method B: for each of the soft/localized modes already identified
    by soft_modes.soft_mode_analysis_3d()/_2d_slices() (`mode_result`
    — one of those functions' return dict), test whether that mode's
    amplitude time series a_n(t) — returned for free by the SVD in
    modes_from_displacements() — is Gaussian (an ordinary, if soft,
    single-well vibration) or bimodal (a double well: a genuine TLS
    "hopping" along that direction).
 
    By default checks exactly the modes soft_modes.py already flagged
    via `mode_result["soft_mode_mask"]` (i.e. the softest N modes,
    optionally participation-ratio-filtered) — so Method B directly
    answers "of the soft spots we found, which ones are actually
    bistable rather than just floppy?" (Falls back to the first 20
    modes if soft_mode_mask isn't present, e.g. if you built
    mode_result by hand.)
 
    A TLS is a localized motion, so a bimodal mode only counts if its participation ratio is below
    `max_participation_ratio` (config.TLS_MAX_PARTICIPATION_RATIO; None = no condition), and only the atoms
    that move with it are flagged: the round(PR * N) atoms with the largest share of the mode.

    Requires mode_result["amplitudes"] — i.e. must come from an MD
    trajectory via soft_modes.py's high-level wrappers, not from
    modes_from_covariance() on a bare CAVIAR Green's tensor alone,
    which has no per-frame amplitudes to test.
 
    Returns
    -------
    dict with:
      "checked_modes" : (M,) the mode indices actually tested
      "is_bimodal_mode": (M,) bool, same order: the amplitude is bimodal
      "participation_ratio": (M,) PR of the checked modes
      "is_tls_mode"   : (M,) bool, same order: bimodal AND PR below
                        max_participation_ratio
      "tls_mode_idx"  : indices (into the FULL mode list) of the TLS modes
      "delta_bic", "separation", "n_switches" : (M,) arrays
      "tls_score"     : (N,) per-atom score — sum of |eigenvector|^2
                        over the TLS modes, for the atoms that move with
                        the mode (participation-weighted, same
                        convention as soft_modes.atom_softness_scores);
                        0 for all other atoms
      "is_tls"        : (N,) bool, tls_score > 0
    """
    if mode_result.get("amplitudes") is None:
        raise ValueError(
            "mode_result has no per-frame amplitudes -- detect_tls_amplitude() "
            "needs output from soft_modes.soft_mode_analysis_3d()/_2d_slices() "
            "(built from an MD trajectory), not modes_from_covariance() on a "
            "bare Green's tensor, which has no per-frame amplitudes to test."
        )
 
    amplitudes = mode_result["amplitudes"]          # (T, K)
    eigenvectors = mode_result["eigenvectors"]       # (N, D, K)
    mode_mask = mode_result.get("soft_mode_mask")
    if mode_mask is None:
        K = amplitudes.shape[1]
        mode_mask = np.zeros(K, dtype=bool)
        mode_mask[:min(20, K)] = True
    else:
        mode_mask = np.asarray(mode_mask).copy()
 
    if n_check_modes is not None:
        idx_true = np.where(mode_mask)[0][:n_check_modes]
        mode_mask = np.zeros_like(mode_mask)
        mode_mask[idx_true] = True
 
    check_idx = np.where(mode_mask)[0]
    X = amplitudes[:, check_idx].T[:, :, None]       # (M, T, 1)
 
    stats = bimodality_test_batch(
        X, delta_bic_threshold=delta_bic_threshold,
        separation_threshold=separation_threshold,
        min_weight_fraction=min_weight_fraction, min_switches=min_switches,
        n_iter=n_iter, seed=seed,
    )
 
    n_atoms = eigenvectors.shape[0]
    is_bimodal = np.asarray(stats["is_tls"], dtype=bool)
    if mode_result.get("participation") is not None:
        pr = np.asarray(mode_result["participation"], dtype=float)[check_idx]
    else:
        share = np.sum(eigenvectors[:, :, check_idx] ** 2, axis=1)               # (N, M), sums to 1 per mode
        pr = 1.0 / (n_atoms * np.sum(share ** 2, axis=0))
    is_tls_mode = is_bimodal if max_participation_ratio is None else is_bimodal & (pr < max_participation_ratio)
    tls_mode_idx = check_idx[is_tls_mode]
    tls_score = np.zeros(n_atoms)
    for j in np.where(is_tls_mode)[0]:
        share = np.sum(eigenvectors[:, :, check_idx[j]] ** 2, axis=1)
        if max_participation_ratio is None:
            tls_score += share
        else:
            n_moving = max(1, int(round(pr[j] * n_atoms)))
            moving = np.argpartition(-share, n_moving - 1)[:n_moving]
            tls_score[moving] += share[moving]
 
    return {
        "checked_modes": check_idx,
        "is_bimodal_mode": is_bimodal,
        "participation_ratio": pr,
        "is_tls_mode": is_tls_mode,
        "tls_mode_idx": tls_mode_idx,
        "delta_bic": stats["delta_bic"],
        "separation": stats["separation"],
        "n_switches": stats["n_switches"],
        "tls_score": tls_score,
        "is_tls": tls_score > 0,
    }

def mode_amplitude_diagnostics(mode_result, n_modes=20, mode_idx=None, seed=0):
    """
    Everything needed to LOOK at P(a_n) for the n_modes softest modes
    (modes_from_displacements() sorts them softest first, so these are
    simply the first n_modes columns of mode_result["amplitudes"]).

    Each amplitude series is shifted to zero mean and divided by its own
    standard deviation, so every mode is shown in units of sigma_n and
    a single Gaussian is the same N(0, 1) curve for all of them.

    Also runs the SAME 1-vs-2-Gaussian fit that detect_tls_amplitude()
    uses (with its default thresholds), so what you see in the plot is
    what the detector saw.

    Parameters
    ----------
    mode_result : dict from soft_mode_analysis_3d() / _2d_slices() entry
    n_modes : int -- how many of the softest modes to include
    mode_idx : array of int, optional -- use exactly these modes instead
        (e.g. the modes with the largest weight on one atom of interest)

    Returns
    -------
    dict (M = number of modes included, T = number of frames):
      mode_idx            (M,)     mode indices (0 = softest)
      a_std               (M, T)   a_n(t) in units of sigma_n, zero mean
      sigma               (M,)     sigma_n in the original amplitude units
      eigenvalues         (M,)
      participation       (M,) or None
      skewness, excess_kurtosis, bimodality_coefficient   (M,)
      delta_bic, separation, n_switches, t_eff            (M,)
      is_tls              (M,) bool -- the detector's verdict (default thresholds)
      means (M,2), sigmas (M,2), weights (M,2) -- the 2-Gaussian fit (in sigma units)
    """
    from scipy.stats import skew, kurtosis
    amps = np.asarray(mode_result["amplitudes"], dtype=float)
    idx = np.arange(min(n_modes, amps.shape[1])) if mode_idx is None else np.asarray(mode_idx, int)
    a = amps[:, idx]                                                        # (T, M)
    T, M = a.shape
    sigma = a.std(axis=0)
    a_std = ((a - a.mean(axis=0)) / np.where(sigma > 0, sigma, 1.0)).T      # (M, T)

    stats = bimodality_test_batch(a_std[:, :, None], seed=seed)
    part = mode_result.get("participation")
    return {
        "mode_idx": idx,
        "a_std": a_std,
        "sigma": sigma,
        "eigenvalues": np.asarray(mode_result["eigenvalues"])[idx],
        "participation": None if part is None else np.asarray(part)[idx],
        "skewness": skew(a_std, axis=1),
        "excess_kurtosis": kurtosis(a_std, axis=1),
        "bimodality_coefficient": np.array([bimodality_coefficient(a_std[m]) for m in range(M)]),
        "delta_bic": stats["delta_bic"],
        "separation": stats["separation"],
        "n_switches": stats["n_switches"],
        "t_eff": stats["t_eff"],
        "is_tls": stats["is_tls"],
        "means": stats["means"][:, :, 0],
        "sigmas": stats["sigmas"],
        "weights": stats["weights"],
    }
 
 
# ---------------------------------------------------------------
# Which modes to show next to a TLS candidate.
# A selector gets (mode_result, atom_row, n_modes) and returns an
# array of mode indices. To add a new rule later (e.g. "the modes this
# atom swings in the most"), write one more function and register it
# here -- nothing else has to change.
# ---------------------------------------------------------------
def _atom_row_in_modes(mode_result, atom):
    """Row of global atom index `atom` in mode_result["eigenvectors"]."""
    idx = mode_result.get("atom_indices")
    return int(atom) if idx is None else int(np.where(np.asarray(idx) == atom)[0][0])


def _select_softest(mode_result, atom_row, n_modes):
    # modes are stored softest first
    return np.arange(min(n_modes, mode_result["eigenvalues"].shape[0]))


def _atom_motion_per_mode(mode_result, atom_row):
    """
    (K,) how much of THIS atom's mean-square motion each mode carries:
    lambda_n * |e_{atom,n}|^2   (eigenvalue = variance of the mode, times the
    atom's share of the unit-norm eigenvector). Summed over all modes it is
    the atom's total mean-square displacement (up to its mass factor).
    """
    ev = np.asarray(mode_result["eigenvectors"])                  # (N, D, K)
    return np.asarray(mode_result["eigenvalues"]) * (ev[atom_row] ** 2).sum(axis=0)


def _select_largest_swing(mode_result, atom_row, n_modes):
    # the modes this atom moves the most in (largest first)
    return np.argsort(_atom_motion_per_mode(mode_result, atom_row))[::-1][:n_modes]


MODE_SELECTORS = {
    "softest": _select_softest,
    "largest_swing": _select_largest_swing,
}


def candidate_diagnostics(tls_A, mode_result, atom, n_modes=10,
                          mode_selection="softest", mode_unit="√amu·Å", seed=0):
    """
    Data for plotting ONE structure-based (Method A) TLS candidate in the
    same format as mode_amplitude_diagnostics(); pass the result to
    visualization.plot.plot_mode_amplitude_grid().

    Panels, in this order:
      1. the atom's position relative to its own cage (the coordinate
         Method A tested) along the HOP AXIS = the line through the centres
         of the two Gaussians Method A fitted.
      2. the same cage position along its direction of LARGEST variance
         (left out when that is the same axis as 1).
      3. n_modes covariance modes chosen by `mode_selection`
         (default "softest"), each labelled with how many times an equal
         share of that mode this atom carries.

    Parameters
    ----------
    tls_A : dict from detect_tls_direct()
    mode_result : dict from soft_mode_analysis_3d()
    atom : int -- global atom index (must have been analysed by detect_tls_direct)
    n_modes : int
    mode_selection : key of MODE_SELECTORS
    mode_unit : unit of the mode amplitudes ("√amu·Å" if mass-weighted, else "Å")
    """
    row = np.where(np.asarray(tls_A["atom_indices"]) == atom)[0]
    if len(row) == 0:
        raise ValueError(f"atom {atom} was not analysed by detect_tls_direct()")
    row = int(row[0])

    # --- the cage coordinate Method A actually tested ---
    cage = np.asarray(tls_A["series"][row], dtype=float)         # (T, D), Angstrom
    cage_c = cage - cage.mean(axis=0)
    means = np.asarray(tls_A["means"][row])                       # (2, D)
    hop = means[1] - means[0]
    hop = hop / (np.linalg.norm(hop) + 1e-300)
    principal = np.linalg.svd(cage_c, full_matrices=False)[2][0]

    columns = [cage_c @ hop]
    labels = [f"atom {atom}: cage position along the hop axis"]
    units = ["Å"]
    eig = [np.nan]
    if abs(hop @ principal) < 0.98:
        columns.append(cage_c @ principal)
        labels.append(f"atom {atom}: cage position, largest-variance axis")
        units.append("Å")
        eig.append(np.nan)

    # --- the modes ---
    if mode_selection not in MODE_SELECTORS:
        raise ValueError(f"mode_selection must be one of {list(MODE_SELECTORS)}")
    m_row = _atom_row_in_modes(mode_result, atom)
    modes = MODE_SELECTORS[mode_selection](mode_result, m_row, n_modes)
    ev = np.asarray(mode_result["eigenvectors"])                  # (N, D, K)
    share = ev.shape[0] * (ev[m_row] ** 2).sum(axis=0)            # (K,) x equal share
    motion = _atom_motion_per_mode(mode_result, m_row)
    motion_pct = 100.0 * motion / motion.sum()                    # % of this atom's motion
    amps = np.asarray(mode_result["amplitudes"], dtype=float)
    for k in modes:
        columns.append(amps[:, k])
        labels.append(f"mode {k}: {share[k]:.1f}x equal share, "
            f"{motion_pct[k]:.1f}% of atom's motion")
        units.append(mode_unit)
        eig.append(float(mode_result["eigenvalues"][k]))

    fake = {"amplitudes": np.stack(columns, axis=1),
            "eigenvalues": np.array(eig), "participation": None}
    diag = mode_amplitude_diagnostics(fake, n_modes=len(columns), seed=seed)
    diag["labels"] = labels
    diag["units"] = units
    diag["title"] = (f"TLS candidate: atom {atom}   (Method A: "
                     f"ΔBIC={tls_A['delta_bic'][atom]:.1f}, separation={tls_A['separation'][row]:.1f}, "
                     f"switches={int(tls_A['n_switches'][row])}, T_eff={tls_A['t_eff'][row]:.0f})")
    return diag