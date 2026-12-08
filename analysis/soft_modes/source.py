# =============================================================
# analysis/soft_modes/source.py
#
# Are soft atoms "sources" of plastic activity? I.e. is high D^2_min
# found around soft atoms (WHERE), and does it appear there first (WHEN)?
#
# Both questions are asked of the same D^2_min field, with the same
# thermal correction and the same null model:
#
#   Thermal baseline.  Soft atoms vibrate more, which by itself inflates
#   their own and their neighbours' D^2_min. With delta_ij(s) = u_j(s) -
#   u_i(s) (relative displacement of bond (i,j) about the mean structure)
#   and C_ij(t) = <delta_ij(s) . delta_ij(s+t)>_s, stationary vibration
#   gives E|delta_ij(s+t) - delta_ij(s)|^2 = 2 C_ij(0) [1 - rho(t)], with
#   rho(t) the normalised autocorrelation. rho(t) is averaged over ALL
#   bonds of the same element pair (thousands of bonds), NOT taken from
#   the bond itself: at large t a single bond's own C_ij(t) is one
#   realisation and would absorb the very rearrangements we want to
#   detect. The expected thermal D^2_min of atom i, n_i neighbours, is
#       baseline_i(t) = (n_i - 3) * mean_j 2 C_ij(0) [1 - rho_pair(j)(t)].
#   excess_i(t) = D^2_min,i(0 -> t) - baseline_i(t).
#   With the MEAN STRUCTURE as reference (default; D^2_min of frame t vs.
#   the mean structure) there is no lag: E|delta_ij|^2 = C_ij(0) and
#       baseline_i = (n_i - 3) * mean_j C_ij(0),   the same for every frame
#   -- except for the edge effect of that reference: the mean is built from the frames it is compared with, so the
#   first and last frames lie farther from it than the middle ones even in a stationary trajectory. With
#   config.D2MIN_EDGE_CORRECTION the baseline therefore gets the predicted frame dependence g_p(t) of the element
#   pair p of every bond (analysis/d2min/compute.py, mean_reference_edge_profile; the time average of g_p is 1, so
#   the time-averaged baseline is unchanged):
#       baseline_i(t) = (n_i - 3) * mean_j C_ij(0) g_p(ij)(t).
#   Every test is run on the raw field AND on the excess.
#
#   Null model.  Soft labels are permuted among atoms with the same
#   (element, coordination number), so element / coordination effects
#   cancel out.
#
#   WHERE (spatial): non-soft atoms with >= 1 soft neighbour vs. none,
#       compared in the final frame.
#   WHEN (temporal): the onset of an atom is the first frame from which
#       its field stays >= a threshold for n_hold frames. For every bond
#       (soft atom, non-soft neighbour) with both onsets,
#       lag = onset_neighbour - onset_soft  (> 0: the soft atom was first).
# =============================================================

import numpy as np
from ase.neighborlist import neighbor_list
from scipy.fft import irfft, next_fast_len, rfft

from utils import unwrap_positions, compute_displacements
from config import D2MIN_EDGE_CORRECTION, D2MIN_EDGE_MAX_LAG


def thermal_baseline_from_profile(profile, i_idx, n_neighbors):
    """
    (flat (N,), series (T, N)) thermal baseline of every atom from a mean_reference_edge_profile() result: the constant
    (n_i - 3) * mean_j C_ij(0), and the same with every bond weighted by the predicted frame dependence of its element
    pair (edge effect of the mean-structure reference, see header). The time average of series is flat.
    """
    N = len(n_neighbors)
    var, kind = profile["bond_variance"], profile["bond_type"]
    per_atom_type = np.stack([np.bincount(i_idx, weights=var * (kind == p), minlength=N)
                              for p in range(profile["shape"].shape[0])]) / n_neighbors     # (P, N)
    flat = (n_neighbors - 3) * per_atom_type.sum(0)
    series = (n_neighbors - 3)[None, :] * (profile["shape"].T @ per_atom_type)
    return flat, series


def thermal_baseline_series(trajectory, i_idx, j_idx, n_neighbors, elements, reference="mean",
                            frame_chunk=64, bond_chunk=500, edge_correction=None):
    """(T, N) expected thermal D^2_min of every atom (see header).
    reference : "mean" (D^2_min vs. the mean structure) or "first" (D^2_min(0 -> t))
    frame_chunk ("mean"), bond_chunk ("first") : frames / bonds whose delta_ij are held at once (memory
    only; delta for all frames and bonds together would be T x B x 3 values).
    edge_correction : reference="mean" only: give the baseline the predicted frame dependence of the mean-structure
        reference (None = config.D2MIN_EDGE_CORRECTION; False = the same value for every frame)"""
    T, N = len(trajectory), len(n_neighbors)
    i_idx, j_idx = np.asarray(i_idx), np.asarray(j_idx)
    positions = np.array([a.positions for a in trajectory])
    box = np.array([a.cell.array.diagonal() for a in trajectory])
    u, _ = compute_displacements(unwrap_positions(positions, box))
    del positions, box
    n_bonds = len(i_idx)

    if edge_correction is None:
        edge_correction = D2MIN_EDGE_CORRECTION
    if reference == "mean" and edge_correction:
        from analysis.d2min.compute import bond_pair_types, mean_reference_edge_profile
        bond_type, _ = bond_pair_types(elements, i_idx, j_idx)
        profile = mean_reference_edge_profile(u, i_idx, j_idx, bond_type, max_lag=D2MIN_EDGE_MAX_LAG)
        return thermal_baseline_from_profile(profile, i_idx, n_neighbors)[1]

    if reference == "mean":
        total = np.zeros(n_bonds)                                       # sum over t of |delta_ij(t)|^2
        for start in range(0, T, frame_chunk):
            frames = u[start:start + frame_chunk]
            delta = frames[:, j_idx] - frames[:, i_idx]                 # (frame_chunk, B, 3)
            total += (delta ** 2).sum(-1).sum(0)
        var = total / T                                                 # C_ij(0), (B,)
        per_atom = np.bincount(i_idx, weights=var, minlength=N) / n_neighbors
        return np.tile((n_neighbors - 3) * per_atom, (T, 1))

    # rho(t) per element pair: ratio of bond-averaged C(t) to bond-averaged C(0)
    _, codes = np.unique(elements, return_inverse=True)
    lo, hi = np.minimum(codes[i_idx], codes[j_idx]), np.maximum(codes[i_idx], codes[j_idx])
    pair_types, pair_type = np.unique(lo * (codes.max() + 1) + hi, return_inverse=True)
    pair_type = pair_type.ravel()
    n_types = len(pair_types)

    # Only two sums over the bonds are needed, so C_ij(tau) is made for bond_chunk bonds at a time:
    #   C_sum[t, p]   = sum of C_ij(t) over the bonds of element pair p      -> rho_p(t)
    #   C0_atom[i, p] = sum of C_ij(0) over the bonds of atom i of pair p
    # and  baseline_i(t) = (n_i - 3) / n_i * sum_p 2 [1 - rho_p(t)] C0_atom[i, p].
    # C_ij(tau) = autocorrelation of delta_ij, by FFT (zero-padded: no periodic wrap-around).
    n_fft = next_fast_len(2 * T - 1, real=True)
    n_pairs_in_time = (T - np.arange(T))[:, None]                       # frame pairs at lag tau
    C_sum = np.zeros((T, n_types))
    C0_atom = np.zeros((N, n_types))
    for start in range(0, n_bonds, bond_chunk):
        bonds = slice(start, start + bond_chunk)
        delta = u[:, j_idx[bonds]] - u[:, i_idx[bonds]]                 # (T, bond_chunk, 3)
        spectrum = rfft(delta, n=n_fft, axis=0)
        power = (spectrum.real ** 2 + spectrum.imag ** 2).sum(-1)
        C = irfft(power, n=n_fft, axis=0)[:T] / n_pairs_in_time         # (T, bond_chunk)
        C[0] = (delta ** 2).sum(-1).mean(0)                             # C_ij(0) without FFT round-off
        of_type = (pair_type[bonds][:, None] == np.arange(n_types)).astype(float)
        C_sum += C @ of_type
        np.add.at(C0_atom, (i_idx[bonds], pair_type[bonds]), C[0])
    rho = C_sum / C_sum[0]
    per_atom = (2.0 * (1.0 - rho)) @ C0_atom.T / n_neighbors[None, :]
    return (n_neighbors - 3)[None, :] * per_atom


def onset_frames(series, thr_quantile=0.9, n_hold=3):
    """First frame from which each atom stays >= threshold for n_hold
    frames (NaN if never). Threshold = thr_quantile of the final frame."""
    T = series.shape[0]
    thr = np.nanquantile(series[-1], thr_quantile)
    above = series >= thr
    held = np.ones_like(above)
    for k in range(n_hold):
        held[: T - k] &= above[k:]
        held[T - k:] = False
    return np.where(held.any(0), held.argmax(0), np.nan), thr


def _spatial_stat(series_final, mask, i_idx, j_idx, n_atoms):
    """mean field of non-soft atoms with a soft neighbour minus those without."""
    n_soft_nb = np.bincount(i_idx, weights=mask[j_idx], minlength=n_atoms)
    near = ~mask & (n_soft_nb > 0)
    far = ~mask & (n_soft_nb == 0)
    return np.nanmean(series_final[near]) - np.nanmean(series_final[far])


def _group_means(series_final, mask, i_idx, j_idx, n_atoms, n_groups=5):
    """mean field of non-soft atoms with k = 0 .. n_groups-1 (last: >=) soft neighbours"""
    k = np.minimum(np.bincount(i_idx, weights=mask[j_idx], minlength=n_atoms).astype(int), n_groups - 1)
    return np.array([np.nanmean(series_final[~mask & (k == g)]) if (~mask & (k == g)).any() else np.nan
                     for g in range(n_groups)])


def _temporal_stat(onset, mask, i_idx, j_idx):
    """(mean lag, fraction soft-first with ties dropped) over (soft, non-soft) bonds."""
    sel = mask[i_idx] & ~mask[j_idx] & np.isfinite(onset[i_idx]) & np.isfinite(onset[j_idx])
    lag = onset[j_idx[sel]] - onset[i_idx[sel]]
    return lag.mean(), (lag > 0).sum() / max((lag != 0).sum(), 1), int(sel.sum())


def soft_source_analysis(trajectory, softness, d2min_series, cutoff,
                         soft_frac=0.1, thr_quantile=0.9, n_hold=3,
                         n_perm=1000, seed=0, reference="mean",
                         spatial=True, temporal=True, max_group=5):
    """
    Parameters
    ----------
    softness : (N,) per-atom softness score (e.g. soft_mode_analysis_3d()["softness"])
    d2min_series : (T, N) D^2_min per frame, e.g. from dynamics.flow_units.d2min_trajectory()
    reference : "mean" if d2min_series is measured from the mean structure (default),
        "first" if it is D^2_min(0 -> t) -- selects the matching thermal baseline
    spatial, temporal : which of the two tests to run. The TEMPORAL test needs a
        series that grows from a fixed starting frame (reference="first"): with the
        mean structure as reference the field is stationary, the "onset" is just
        the waiting time to the first fluctuation above the threshold, and atoms
        that vibrate more (soft atoms) trivially cross it earlier.

    Returns
    -------
    dict with
      soft_mask, n_soft_neighbours, baseline (T, N), excess (T, N)
      fields : {"raw": ..., "excess": ...}, each a dict with
          spatial  : observed, null_mean, null_std, z, p, n_near,
                     by_n_soft_neighbours {k: (n_atoms, mean field)}
          temporal : threshold, n_onsets, n_bonds, mean_lag, mean_lag_null_*,
                     mean_lag_z, frac_soft_first, frac_null_*, frac_z
    """
    rng = np.random.default_rng(seed)
    d2min_series = np.asarray(d2min_series, dtype=float)
    atoms0 = trajectory[0]
    N = len(atoms0)
    elements = np.array(atoms0.get_chemical_symbols())
    i_idx, j_idx = neighbor_list("ij", atoms0, cutoff)         # each bond in both directions
    n_nb = np.bincount(i_idx, minlength=N)

    soft = softness >= np.quantile(softness, 1 - soft_frac)
    n_soft_nb = np.bincount(i_idx, weights=soft[j_idx], minlength=N).astype(int)

    baseline = thermal_baseline_series(trajectory, i_idx, j_idx, n_nb, elements, reference)
    excess = d2min_series - baseline

    # permuted soft labels, shared by every test below
    groups = {}
    for a in range(N):
        groups.setdefault((elements[a], n_nb[a]), []).append(a)
    groups = [np.array(g) for g in groups.values()]
    perm_masks = []
    for _ in range(n_perm):
        m = np.zeros(N, dtype=bool)
        for g in groups:
            m[g] = rng.permutation(soft[g])
        perm_masks.append(m)

    def z_and_null(obs, null):
        null = np.asarray(null)
        return null.mean(), null.std(), (obs - null.mean()) / null.std()

    fields = {}
    for name, series in (("raw", d2min_series), ("excess", excess)):
        final = series[-1]

        out = {}
        if spatial:
            obs = _spatial_stat(final, soft, i_idx, j_idx, N)
            null = [_spatial_stat(final, m, i_idx, j_idx, N) for m in perm_masks]
            nm, ns, z = z_and_null(obs, null)
            by_k = {}
            for k in range(max_group + 1):
                sel = ~soft & ((n_soft_nb == k) if k < max_group else (n_soft_nb >= k))
                if sel.any():
                    by_k[k] = (int(sel.sum()), float(np.nanmean(final[sel])))
            null_groups = np.array([_group_means(final, m, i_idx, j_idx, N, n_groups=max_group + 1)
                                    for m in perm_masks])
            spatial = dict(observed=obs, null_mean=nm, null_std=ns, z=z,
                           null_by_n_soft_neighbours={
                               g: (float(np.nanmean(null_groups[:, g])), float(np.nanstd(null_groups[:, g])))
                               for g in range(null_groups.shape[1])},
                           p=(np.sum(np.array(null) >= obs) + 1) / (n_perm + 1),
                           n_near=int((~soft & (n_soft_nb > 0)).sum()),
                           by_n_soft_neighbours=by_k)
            out["spatial"] = spatial
        if temporal:
            onset, thr = onset_frames(series, thr_quantile, n_hold)
            lag, frac, n_bonds = _temporal_stat(onset, soft, i_idx, j_idx)
            null = np.array([_temporal_stat(onset, m, i_idx, j_idx)[:2] for m in perm_masks])
            lm, ls, lz = z_and_null(lag, null[:, 0])
            fm, fs, fz = z_and_null(frac, null[:, 1])
            temporal = dict(threshold=thr, n_onsets=int(np.isfinite(onset).sum()),
                            n_bonds=n_bonds, mean_lag=lag, mean_lag_null_mean=lm,
                            mean_lag_null_std=ls, mean_lag_z=lz,
                            frac_soft_first=frac, frac_null_mean=fm, frac_null_std=fs,
                            frac_z=fz)
            out["temporal"] = temporal
        fields[name] = out

    return dict(soft_mask=soft, n_soft_neighbours=n_soft_nb,
                baseline=baseline, excess=excess, fields=fields)