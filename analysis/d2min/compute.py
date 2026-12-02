# =============================================================
# analysis/d2min/compute.py — non-affine displacement (D^2_min)
#
# Implements the Falk & Langer (1998) local non-affine squared
# displacement, used to identify STZ-like / "flow unit"-like
# rearrangement events between two configurations of the same
# system. No applied external deformation is required — this
# works directly on a purely thermal trajectory by comparing
# any two frames.
#
# Reference:
#   Falk, M. L. & Langer, J. S. (1998). Dynamics of viscoplastic
#   deformation in amorphous solids. Phys. Rev. E, 57, 7192-7205.
# =============================================================

import numpy as np

from ckernels import d2min as d2min_kernel, neighbor_list
from cutoffs import CUTOFF_DICT
from utils import unwrap_positions, compute_displacements


def reference_bonds(atoms_ref, cutoff=CUTOFF_DICT):
    """
    Everything of D^2_min that depends only on the reference configuration:
    the neighbor pairs and the reference bond vectors, grouped by central
    atom. A series against one reference builds this once.

    Returns
    -------
    bounds : (N+1,) int array -- the bonds of atom i are bounds[i]:bounds[i+1]
    j_idx  : (B,) int array -- neighbor atom of every bond
    r0     : (B, 3) array -- reference bond vectors
    """
    # i, j : neighbor atom-index pairs (topology fixed at the REFERENCE frame)
    # S    : integer periodic-image shift per pair AT THE REFERENCE FRAME,
    #        so the reference bond vector is  r0 = pos[j] - pos[i] + S @ cell
    i_idx, j_idx, S = neighbor_list(atoms_ref, cutoff)
    pos_ref = atoms_ref.positions
    r0 = (pos_ref[j_idx] - pos_ref[i_idx]) + S @ atoms_ref.cell.array  # distance between neighbors

    # Group neighbor pairs by central atom i.
    order = np.argsort(i_idx, kind="stable")
    bounds = np.searchsorted(i_idx[order], np.arange(len(atoms_ref) + 1))
    return bounds, j_idx[order], r0[order]


def compute_d2min(atoms_ref, atoms_cur, cutoff=CUTOFF_DICT, min_neighbors=4, bonds=None):
    """
    Compute the non-affine squared displacement D^2_min for every
    atom, between a reference configuration (t0) and a comparison
    configuration (t) of the same system.

    Parameters
    ----------
    atoms_ref : ase.Atoms
        Reference configuration (t0).
    atoms_cur : ase.Atoms
        Comparison configuration (t).
    cutoff : float or dict
        Neighbor cutoff radius (Å) defining each atom's local
        neighborhood, evaluated in the REFERENCE configuration.
        Defaults to cutoffs.CUTOFF_DICT — a dict keyed by
        (Z_i, Z_j) real-atomic-number pairs, giving each of
        Zr-Zr/Zr-Cu/Cu-Cu its own g(r)-derived cutoff (the first
        MINIMUM after the first peak — the full coordination shell,
        not just the literal bond distance; see config.py's
        comment on CUTOFF_* vs PEAK_* for why D^2_min specifically
        wants the minimum-based one). A plain float also still
        works, for a single global cutoff.
    min_neighbors : int
        Atoms with fewer neighbors than this are skipped (too few
        vectors for a stable 3x3 fit) and assigned NaN.
    bonds : tuple, optional
        reference_bonds(atoms_ref, cutoff) -- pass it when many frames are
        compared with the same reference. Default: built here.

    Returns
    -------
    d2min : (N,) np.ndarray
        Non-affine squared displacement per atom (Å^2). NaN where
        the local fit could not be performed.
    F_all : (N, 3, 3) np.ndarray
        Best-fit local affine deformation gradient per atom.
        NaN rows where skipped.

    Notes
    -----
    The neighbor TOPOLOGY (which atoms are neighbors of atom i) is
    built once from the reference configuration and reused — that
    part is standard practice, valid as long as the neighbor *set*
    doesn't change much between frames (true here for a thermal
    trajectory).

    However, the periodic-image bookkeeping is NOT reused: LAMMPS
    dump files store coordinates wrapped back into the primary cell
    at every frame (no image flags in this dump), so an atom that
    drifts across a boundary appears to "teleport" by one full box
    length even though nothing physically moved far. If we naively
    reused the reference frame's periodic shift S, that teleport
    would show up as a spurious, huge D^2_min for every atom
    involved. Instead, the current-frame relative vectors are
    recomputed with a fresh minimum-image reduction, which is
    robust to individual atoms being rewrapped between frames.
    """
    if bonds is None:
        bonds = reference_bonds(atoms_ref, cutoff)
    bounds, j_idx, r0 = bonds

    box_cur = np.diag(atoms_cur.cell.array)  # assumes an orthogonal box (true here)

    # Per atom, in C (ckernels/_kernels.c):
    #   r1_j = current bond vectors, fresh minimum-image reduction, NOT a reused S
    #          (robust even if atom i or j individually got rewrapped into a
    #          different periodic image between frames)
    #   least-squares affine fit:  F = argmin_F sum_j |r1_j - F r0_j|^2
    #   closed form:  F = X @ Y^-1,  X = sum_j r1_j (outer) r0_j,  Y = sum_j r0_j (outer) r0_j
    #   D^2_min = sum_j |r1_j - F r0_j|^2
    # Atoms with a singular Y (degenerate, near-coplanar neighborhood, rare) stay NaN.
    return d2min_kernel(atoms_cur.positions, box_cur, bounds, j_idx, r0, min_neighbors)


def mean_structure_positions(trajectory):
    """
    (N, 3) time-average position of every atom over the whole trajectory
    (positions unwrapped first, see utils.unwrap_positions) -- the "average
    structure" used as the D^2_min reference.
    """
    positions = np.array([a.positions for a in trajectory])
    box = np.array([a.cell.array.diagonal() for a in trajectory])
    _, mean_positions = compute_displacements(unwrap_positions(positions, box))
    return mean_positions


def d2min_trajectory(trajectory, t0=0, frame_step=1, cutoff=CUTOFF_DICT,
                     reference_positions=None, reference="mean", max_frames=None):
    """
    Compute D^2_min at every frame relative to a fixed reference
    structure, across a full loaded trajectory. By default the reference
    is the average structure of the whole trajectory (reference="mean").

    Parameters
    ----------
    trajectory : list of ase.Atoms
    t0 : int
        Index of the reference frame. With reference="mean" only its cell
        and species are used (the positions are the mean structure).
    frame_step : int
        Stride between compared frames (1 = every frame).
    cutoff : float or dict — see compute_d2min's docstring.
    reference_positions : (N, 3) array, optional
        If given, the reference configuration is trajectory[t0] with its
        positions replaced by these (overrides `reference`).
    reference : "mean" (default) or "first"
        "mean": the average structure of the whole trajectory
        (mean_structure_positions). "first": trajectory[t0] itself, so
        D^2_min(t0 -> t) grows from zero -- needed where a field that
        starts at a fixed frame is wanted (e.g. the onset-time test in
        scripts/run_soft_mode_tls_pipeline.py).
    max_frames : int or None
        Compare only the first max_frames frames. The reference is still the one of the whole trajectory, so these
        fields are the same as the first ones of the full series.

    Returns
    -------
    d2min_series : list of (N,) np.ndarray — one per compared frame
    frame_indices : list of int — which frames were compared to the reference
    """
    if reference not in ("mean", "first"):
        raise ValueError(f"reference must be 'mean' or 'first', got {reference!r}")
    atoms_ref = trajectory[t0]
    if reference_positions is None and reference == "mean":
        reference_positions = mean_structure_positions(trajectory)
    if reference_positions is not None:
        atoms_ref = atoms_ref.copy()
        atoms_ref.positions = reference_positions
    frame_indices = list(range(0, len(trajectory), frame_step))[:max_frames]
    bonds = reference_bonds(atoms_ref, cutoff)     # same reference for every frame
    d2min_series = [
        compute_d2min(atoms_ref, trajectory[idx], cutoff=cutoff, bonds=bonds)[0]
        for idx in frame_indices
    ]
    return d2min_series, frame_indices

def d2min_consecutive_trajectory(trajectory, cutoff=CUTOFF_DICT):
    """
    Compute D^2_min between every pair of CONSECUTIVE frames
    (frame 0→1, 1→2, ..., N-2→N-1) — distinct from d2min_trajectory
    above, which compares every frame against one FIXED reference
    frame. This is the "how much did each atom rearrange during
    this specific step" view, rather than "how far has each atom
    drifted from where it started".

    Also returns the CUMULATIVE sum of D^2_min per atom over the
    trajectory — i.e. cumulative[k] is the running total of
    non-affine squared displacement each atom has accumulated by
    frame k. Since D^2_min >= 0 always, this is monotonically
    non-decreasing per atom — it only ever grows — which is the
    quantity the animations below color atoms by.

    Parameters
    ----------
    trajectory : list of ase.Atoms
    cutoff : float or dict — see compute_d2min's docstring.

    Returns
    -------
    d2min_series : list of (N,) np.ndarray, length n_frames-1 —
        D^2_min for step k -> k+1, at index k.
    cumulative : (n_frames, N) np.ndarray —
        cumulative[0] is all zeros (no motion yet); cumulative[k]
        for k>0 is the running sum of d2min_series[0..k-1].
    """
    n_frames = len(trajectory)
    n_atoms = len(trajectory[0])

    d2min_series = []
    for k in range(n_frames - 1):
        d2min, _ = compute_d2min(trajectory[k], trajectory[k + 1], cutoff=cutoff)
        # NaN atoms (too few neighbors that step) contribute 0 to the
        # running total rather than poisoning every subsequent frame.
        d2min_series.append(np.nan_to_num(d2min, nan=0.0))

    cumulative = np.zeros((n_frames, n_atoms))
    for k in range(1, n_frames):
        cumulative[k] = cumulative[k - 1] + d2min_series[k - 1]

    return d2min_series, cumulative
