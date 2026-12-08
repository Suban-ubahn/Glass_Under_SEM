import numpy as np

from graph.build import atoms_to_pyg
from graph.defects import compute_degrees, classify_defects_statistical
from analysis.d2min.compute import (
    d2min_trajectory, bond_pair_types, mean_reference_displacements, mean_reference_edge_profile,
)

from scipy.spatial import cKDTree
from ase.neighborlist import neighbor_list
from analysis.soft_modes.source import thermal_baseline_series, thermal_baseline_from_profile
from holes.fft import compute_Vcell, compute_Vloch, find_hole_peaks, voxel_to_position
from config import (
    DEFECT_K, VOXEL_EDGE, D2MIN_EDGE_CORRECTION, D2MIN_EDGE_MAX_LAG, D2MIN_EDGE_MIDDLE_FRACTION,
    D2MIN_EDGE_SHARE_TOLERANCE, D2MIN_EDGE_DRIFT_NOISE_FACTOR,
)
from cutoffs import CUTOFF_DICT

def _d2min_excess_series(trajectory, d2min_series, cutoff):
    """
    D^2_min (vs. the mean structure) minus its expected thermal value (thermal
    baseline, reference="mean"), per atom and frame -- the same "excess" as in
    analysis/soft_modes/source.py (definition in that file's header).
    """
    atoms0 = trajectory[0]
    i_idx, j_idx = neighbor_list("ij", atoms0, cutoff)
    n_nb = np.bincount(i_idx, minlength=len(atoms0))
    elements = np.array(atoms0.get_chemical_symbols())
    baseline = thermal_baseline_series(trajectory, i_idx, j_idx, n_nb, elements, reference="mean")
    return np.asarray(d2min_series, dtype=float) - baseline


def compute_d2min_edge_effect(trajectory, d2min_series, cutoff=CUTOFF_DICT, max_lag=D2MIN_EDGE_MAX_LAG,
                              middle_fraction=D2MIN_EDGE_MIDDLE_FRACTION,
                              share_tolerance=D2MIN_EDGE_SHARE_TOLERANCE,
                              drift_noise_factor=D2MIN_EDGE_DRIFT_NOISE_FACTOR):
    """
    How much of the frame dependence of D^2_min (against the MEAN STRUCTURE) is the edge effect of that reference,
    and how much is something else.

    The mean structure is built from the very frames it is compared with, so even a stationary trajectory has its
    largest D^2_min in the first and last frames (derivation: analysis/d2min/compute.py, header of the edge-effect
    section). That frame dependence is predicted from the bond displacements alone (mean_reference_edge_profile) and
    compared with the mean D^2_min over all atoms per frame, the quantity of the comparison plots:

        observed(t)  = mean_atoms D^2_min(t)  - its time average
        predicted(t) = mean_atoms [thermal baseline with edge effect(t) - the constant baseline]
        residual(t)  = observed(t) - predicted(t)

    Edge rise = mean of a profile over the outer frames (the first and last (1 - middle_fraction) / 2 of the frames) minus
    its mean over the middle ones. share = predicted rise / observed rise: how much of the observed rise is the
    time-average artefact. Whatever is not in the prediction stays in the residual: a slow change of the whole
    structure (drift, ageing: antisymmetric in time, summarised by its linear trend), something stationary but larger
    at the edges than the model says, or real rearrangements.

    noise_rms is the sampling noise of the atom average alone (rms over the frames of half the difference of the mean
    D^2_min of two random halves of the atoms). A single trajectory has additional, collective scatter around the
    prediction that this does not contain: the residual of a perfectly stationary trajectory is typically above it.

    Parameters
    ----------
    d2min_series : (T, N) D^2_min of every frame against the mean structure (d2min_trajectory with its defaults).
    max_lag, middle_fraction, share_tolerance, drift_noise_factor : config.D2MIN_EDGE_MAX_LAG / _MIDDLE_FRACTION /
        _SHARE_TOLERANCE / _DRIFT_NOISE_FACTOR.

    Returns dict
      frames, mean_d2min (A^2, time average), observed, predicted, residual   (T,) in A^2
      summary : per profile (observed / predicted / residual) first, last, middle, edge (outer frames), rms;
          edge_significant (observed rise > noise_rms), edge_share, is_artefact (|1 - edge_share| <= share_tolerance),
          share_tolerance, has_drift (antisymmetric residual rms > drift_noise_factor * noise_rms), explained (1 - sum residual^2 /
          sum observed^2, for information), residual_symmetric_rms, residual_antisymmetric_rms, residual_trend (linear change
          over the run, A^2), noise_rms, applied (config.D2MIN_EDGE_CORRECTION), middle (lo, hi)
      bond : labels, n_bonds, observed, shape  -- (P, T) bond-level profiles |delta|^2(t) / time average, observed and predicted
    """
    d2 = np.asarray(d2min_series, dtype=float)
    T = len(trajectory)
    if d2.shape[0] != T:
        raise ValueError(f"d2min_series has {d2.shape[0]} frames, the trajectory {T}: pass the series of every frame")

    atoms0 = trajectory[0]
    i_idx, j_idx = neighbor_list("ij", atoms0, cutoff)
    n_nb = np.bincount(i_idx, minlength=len(atoms0))
    elements = np.array(atoms0.get_chemical_symbols())
    bond_type, labels = bond_pair_types(elements, i_idx, j_idx)
    profile = mean_reference_edge_profile(mean_reference_displacements(trajectory), i_idx, j_idx, bond_type,
                                          max_lag=max_lag)
    flat, series = thermal_baseline_from_profile(profile, i_idx, n_nb)

    valid = np.isfinite(d2).all(axis=0) & np.isfinite(series).all(axis=0) & np.isfinite(flat)
    mean_d2 = d2[:, valid].mean(axis=1)
    observed = mean_d2 - mean_d2.mean()
    predicted = (series[:, valid] - flat[valid][None, :]).mean(axis=1)
    residual = observed - predicted

    atoms = np.random.default_rng(0).permutation(np.flatnonzero(valid))       # two halves of the atoms: sampling noise
    half = len(atoms) // 2
    noise = (d2[:, atoms[:half]].mean(axis=1) - d2[:, atoms[half:2 * half]].mean(axis=1)) / 2.0
    noise_rms = float(np.sqrt(((noise - noise.mean()) ** 2).mean())) if half > 0 else float("nan")

    lo = int(round(T * (1.0 - middle_fraction) / 2.0))
    hi = max(T - lo, lo + 1)
    outer = np.r_[0:lo, hi:T]

    def row(x):
        return {"first": float(x[0]), "last": float(x[-1]), "middle": float(x[lo:hi].mean()),
                "edge": float(x[outer].mean()) if len(outer) else float("nan"),
                "rms": float(np.sqrt((x ** 2).mean()))}

    rows = {"observed": row(observed), "predicted": row(predicted), "residual": row(residual)}
    rise_obs = rows["observed"]["edge"] - rows["observed"]["middle"]
    rise_pred = rows["predicted"]["edge"] - rows["predicted"]["middle"]
    share = rise_pred / rise_obs if rise_obs > 0 else float("nan")
    ss = float((observed ** 2).sum())
    t = np.arange(T) - (T - 1) / 2.0
    summary = dict(rows)
    summary.update({
        "edge_rise_observed": rise_obs, "edge_rise_predicted": rise_pred, "edge_share": share,
        "edge_significant": bool(rise_obs > noise_rms), "share_tolerance": share_tolerance,
        "is_artefact": bool(abs(1.0 - share) <= share_tolerance),
        "explained": 1.0 - float((residual ** 2).sum()) / ss if ss > 0 else float("nan"),
        "residual_symmetric_rms": float(np.sqrt((((residual + residual[::-1]) / 2) ** 2).mean())),
        "residual_antisymmetric_rms": float(np.sqrt((((residual - residual[::-1]) / 2) ** 2).mean())),
        "residual_trend": float((t * residual).sum() / (t ** 2).sum() * (T - 1)) if T > 1 else 0.0,
        "noise_rms": noise_rms, "applied": bool(D2MIN_EDGE_CORRECTION), "middle": (lo, hi),
    })
    summary["has_drift"] = bool(summary["residual_antisymmetric_rms"] > drift_noise_factor * noise_rms)
    summary["drift_noise_factor"] = drift_noise_factor
    return {"frames": np.arange(T), "mean_d2min": float(mean_d2.mean()), "observed": observed,
            "predicted": predicted, "residual": residual, "summary": summary,
            "bond": {"labels": labels, "n_bonds": profile["n_bonds"], "observed": profile["observed"],
                     "shape": profile["shape"]}}


def print_d2min_edge_effect(edge):
    """Summary of compute_d2min_edge_effect(): observed vs. predicted edge effect and what is left."""
    s = edge["summary"]
    lo, hi = s["middle"]
    mean = edge["mean_d2min"]
    print(f"\n-- D^2_min edge effect of the mean-structure reference "
          f"(mean D^2_min over atoms and frames: {mean:.4f} A^2; frame profile minus its time average, A^2) --")
    print(f"  {'':11s}{'first':>10s}{'last':>10s}{'middle':>10s}{'outer':>10s}{'rms':>10s}"
          f"      (middle = frames {lo}..{hi - 1}, outer = the others)")
    for name in ("observed", "predicted", "residual"):
        r = s[name]
        print(f"  {name:11s}{r['first']:>+10.4f}{r['last']:>+10.4f}{r['middle']:>+10.4f}{r['edge']:>+10.4f}{r['rms']:>10.4f}")
    b = edge["bond"]
    for p, label in enumerate(b["labels"]):
        o, g = b["observed"][p], b["shape"][p]
        print(f"  bonds {label} ({b['n_bonds'][p]} bonds), |delta|^2 relative to its time average, first / last / middle: "
              f"observed {o[0]:.3f} / {o[-1]:.3f} / {o[lo:hi].mean():.3f}, predicted {g[0]:.3f} / {g[-1]:.3f} / {g[lo:hi].mean():.3f}")
    ro, rp, share = s["edge_rise_observed"], s["edge_rise_predicted"], s["edge_share"]
    print(f"  edge rise (outer minus middle frames): observed {ro:+.4f} A^2 ({ro / mean:+.1%} of the mean D^2_min), "
          f"predicted {rp:+.4f} A^2 ({rp / mean:+.1%})")
    if not s["edge_significant"]:
        print(f"  -> no edge rise above the sampling noise of the atom average ({s['noise_rms']:.4f} A^2): "
              f"nothing for the time-average artefact to explain")
    elif s["is_artefact"]:
        print(f"  -> the prediction covers {share:.0%} of the observed edge rise (tolerance +-{s['share_tolerance']:.0%}): "
              f"the edge rise IS the time-average artefact")
    elif share < 1.0:
        print(f"  -> the prediction covers only {share:.0%} of the observed edge rise (tolerance +-{s['share_tolerance']:.0%}): "
              f"the rest of it comes from other contributions (see the residual)")
    else:
        print(f"  -> the prediction is {share:.0%} of the observed edge rise (tolerance +-{s['share_tolerance']:.0%}): "
              f"it exceeds what is observed, other contributions lower the edges")
    if s["has_drift"]:
        print(f"  -> a drift-like contribution (antisymmetric in time) is present: its rms is "
              f"{s['residual_antisymmetric_rms'] / s['noise_rms']:.1f} x the sampling noise (limit {s['drift_noise_factor']:g} x). "
              f"It is not part of the prediction and stays in the excess")
    print(f"  residual: symmetric part rms {s['residual_symmetric_rms']:.4f} A^2, antisymmetric (drift-like) part rms "
          f"{s['residual_antisymmetric_rms']:.4f} A^2, linear trend {s['residual_trend']:+.4f} A^2 over the run "
          f"({s['residual_trend'] / mean:+.1%} of the mean D^2_min); sampling noise of the atom average alone: "
          f"rms {s['noise_rms']:.4f} A^2; the prediction explains {s['explained']:.0%} of the variation of the mean D^2_min")
    print("  " + ("subtracted from the thermal baseline of every excess (config.D2MIN_EDGE_CORRECTION = True); "
                  "what is left in the residual stays in the excess" if s["applied"] else
                  "NOT subtracted (config.D2MIN_EDGE_CORRECTION = False): the excess still contains it"))


def compute_d2min_defect_stats(trajectory, cutoff=CUTOFF_DICT, k=DEFECT_K):
    """
    Split D^2_min (relative to the mean structure) into defect-atom and non-defect-
    atom populations, using a FIXED defect mask computed once from
    frame 0 — so any change in the two populations' d2min over time
    reflects dynamics, not a shifting defect definition.
    """
    d2min_series, frame_indices = d2min_trajectory(
        trajectory, t0=0, frame_step=1, cutoff=cutoff,
    )

    atoms0 = trajectory[0]
    g0 = atoms_to_pyg(atoms0, cutoff)
    degrees0 = compute_degrees(g0)
    Z0 = g0.x.view(-1)
    mask = np.asarray(classify_defects_statistical(degrees0, Z0, k=k))

    excess_series = _d2min_excess_series(trajectory, d2min_series, cutoff)
    edge_effect = compute_d2min_edge_effect(trajectory, d2min_series, cutoff)

    mean_defect, mean_nondefect = [], []
    median_defect, median_nondefect = [], []
    mean_defect_excess, mean_nondefect_excess = [], []

    for i in range(len(frame_indices)):
        d2min = d2min_series[i]
        excess = excess_series[i]
        mean_defect_excess.append(np.nanmean(excess[mask]) if mask.any() else np.nan)
        mean_nondefect_excess.append(np.nanmean(excess[~mask]) if (~mask).any() else np.nan)
        mean_defect.append(np.nanmean(d2min[mask]) if mask.any() else np.nan)
        mean_nondefect.append(np.nanmean(d2min[~mask]) if (~mask).any() else np.nan)
        median_defect.append(np.nanmedian(d2min[mask]) if mask.any() else np.nan)
        median_nondefect.append(np.nanmedian(d2min[~mask]) if (~mask).any() else np.nan)

    return {
        "frame_indices": np.array(frame_indices),
        "mean_defect": np.array(mean_defect),
        "mean_nondefect": np.array(mean_nondefect),
        "median_defect": np.array(median_defect),
        "median_nondefect": np.array(median_nondefect),
        "mean_defect_excess": np.array(mean_defect_excess),        # D^2_min minus its thermal baseline
        "mean_nondefect_excess": np.array(mean_nondefect_excess),
        "defect_fraction": mask.mean(),  # now a single fixed number, not a series
        "mask": mask,
        "edge_effect": edge_effect,  # compute_d2min_edge_effect(): edge effect of the mean-structure reference
    }

def compute_d2min_hole_distance_stats(trajectory, cutoff=CUTOFF_DICT,
                                       voxel_edge=VOXEL_EDGE, n_bins=3):
    """
    For every frame, redetect FFT hole peaks (holes/fft.py) on that
    frame's own density field, compute each atom's distance to the
    nearest current hole peak, and bin atoms into n_bins groups by
    that distance (tertiles by default: near/mid/far). Tracks mean
    D^2_min per distance group over time.
 
    Bin membership is recomputed every frame since hole positions move
    — this tests whether d2min tracks proximity to wherever holes
    currently are, not proximity to a fixed initial layout. Since the
    quantile edges are recomputed per frame too, each bin's distance
    range drifts over the trajectory; bin_edges is returned so callers
    can report e.g. an averaged range per bin.
    """
    d2min_series, frame_indices = d2min_trajectory(
        trajectory, t0=0, frame_step=1, cutoff=cutoff,
    )
 
    excess_series = _d2min_excess_series(trajectory, d2min_series, cutoff)
    edge_effect = compute_d2min_edge_effect(trajectory, d2min_series, cutoff)

    n_frames = len(frame_indices)
    bin_means = np.full((n_frames, n_bins), np.nan)
    bin_means_excess = np.full((n_frames, n_bins), np.nan)
    bin_edges = np.full((n_frames, n_bins + 1), np.nan)
 
    for i, frame in enumerate(frame_indices):
        atoms = trajectory[frame]
        d2min = d2min_series[i]
        excess = excess_series[i]
 
        Vcell = compute_Vcell(atoms, voxel_edge)
        Vloch = compute_Vloch(Vcell, voxel_edge)
        peak_idx, peak_v = find_hole_peaks(Vloch)
        hole_pos = voxel_to_position(peak_idx, voxel_edge)
 
        if len(hole_pos) == 0:
            continue
 
        tree = cKDTree(hole_pos)
        dist, _ = tree.query(atoms.positions)
 
        edges = np.quantile(dist, np.linspace(0, 1, n_bins + 1))
        bin_edges[i] = edges
        bin_idx = np.clip(np.digitize(dist, edges[1:-1]), 0, n_bins - 1)
 
        for b in range(n_bins):
            mask = bin_idx == b
            if mask.any():
                bin_means[i, b] = np.nanmean(d2min[mask])
                bin_means_excess[i, b] = np.nanmean(excess[mask])
 
    return {
        "frame_indices": np.array(frame_indices),
        "bin_means": bin_means,  # shape (n_frames, n_bins); column 0 = nearest to holes
        "bin_means_excess": bin_means_excess,  # same shape; D^2_min minus its thermal baseline
        "bin_edges": bin_edges,  # shape (n_frames, n_bins+1), Å; quantile edges, recomputed per frame
        "edge_effect": edge_effect,  # compute_d2min_edge_effect(): edge effect of the mean-structure reference
    }