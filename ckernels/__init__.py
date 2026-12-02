# =============================================================
# ckernels -- C versions of the slowest loops (_kernels.c)
#
# Thin wrappers that turn atoms / arrays into the contiguous buffers the C
# functions expect. The C extension is compiled by  pip install -e .  in the
# project root (setup.py; needs a C compiler); run it again after _kernels.c
# has changed, and once in every conda environment / Python version.
# =============================================================

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from ase.data import atomic_numbers
from ase.neighborlist import neighbor_list as ase_neighbor_list

try:
    from ckernels import _kernels
except ImportError as error:
    raise ImportError(
        "the C kernels are not built for this Python: run  pip install -e .  in the project root "
        "(needs a C compiler, e.g. gcc)"
    ) from error


def _atomic_number(key):
    return atomic_numbers[key] if isinstance(key, str) else int(key)


def _cutoff_table(species, cutoff, dtype):
    """(S, S) table of pair cutoffs for the atomic numbers in `species` (sorted, unique)."""
    table = np.zeros((len(species), len(species)), dtype=dtype)
    index = {int(z): k for k, z in enumerate(species)}
    for (a, b), value in cutoff.items():
        a, b = _atomic_number(a), _atomic_number(b)
        if a in index and b in index:
            table[index[a], index[b]] = table[index[b], index[a]] = value
    return table


def neighbor_list(atoms, cutoff):
    """
    (i, j, S) as ase.neighborlist.neighbor_list("ijS", atoms, cutoff): the same pairs and periodic shifts,
    sorted by i (the order of the neighbours of one atom may differ from ASE's).

    cutoff : float, or dict {(Z_i, Z_j): Å} (pairs that are not listed are no neighbours).
    The C search covers orthogonal, fully periodic cells whose edges are at least 3 times the largest
    cutoff; everything else is handed to ASE.
    """
    cell = atoms.cell.array
    box = np.ascontiguousarray(np.diag(cell), dtype=np.float64)
    numbers = atoms.numbers
    orthogonal = bool(atoms.pbc.all()) and np.array_equal(cell, np.diag(box))
    if orthogonal and len(atoms) and (isinstance(cutoff, dict) or np.isscalar(cutoff)):
        species, index = np.unique(numbers, return_inverse=True)
        if isinstance(cutoff, dict):
            table = _cutoff_table(species, cutoff, np.float64)
        else:
            table = np.full((len(species), len(species)), cutoff, dtype=np.float64)
        largest = table.max()
        if largest > 0 and np.all(box >= 3.0 * largest):
            i, j, S = _kernels.neighbors(
                np.ascontiguousarray(atoms.positions, dtype=np.float64), box,
                np.ascontiguousarray(index.ravel(), dtype=np.int32), np.ascontiguousarray(table), len(species),
            )
            return (np.frombuffer(i, dtype=np.int64), np.frombuffer(j, dtype=np.int64),
                    np.frombuffer(S, dtype=np.int64).reshape(-1, 3))
    return ase_neighbor_list("ijS", atoms, cutoff)


def defect_edges(positions, numbers, cutoff):
    """
    (2, E) int64 edges between atoms with 0 < distance < cutoff, no periodic images, in single precision,
    ordered by the first, then the second atom.

    positions : (M, 3) float32;  numbers : (M,) atomic numbers;  cutoff : float or dict {(Z_i, Z_j): Å}
    (a dict has to list every pair of the species present).
    """
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    species, index = np.unique(np.asarray(numbers).astype(np.int64), return_inverse=True)
    if isinstance(cutoff, dict):
        table = np.array([[cutoff[(a, b)] for b in species.tolist()] for a in species.tolist()],
                         dtype=np.float32)
    else:
        table = np.full((len(species), len(species)), cutoff, dtype=np.float32)
    edges = _kernels.defect_edges(positions, np.ascontiguousarray(index.ravel(), dtype=np.int32),
                                  np.ascontiguousarray(table), len(species))
    return np.frombuffer(edges, dtype=np.int64).reshape(-1, 2).T.copy()


def add_spheres(grid, voxels, offsets):
    """
    grid[(voxel + offset) % grid.shape] += 1 for every voxel (n, 3) and offset (k, 3), in place.
    grid : C-contiguous float32 (nx, ny, nz).
    """
    if grid.dtype != np.float32 or grid.ndim != 3 or not grid.flags.c_contiguous:
        raise ValueError("grid must be a C-contiguous 3-D float32 array")
    _kernels.add_spheres(grid, np.ascontiguousarray(voxels, dtype=np.int64),
                         np.ascontiguousarray(offsets, dtype=np.int64), *grid.shape)


def d2min(positions, box, bounds, j, r0, min_neighbors):
    """
    D^2_min of every atom of one frame. Neighbours of atom a are the entries bounds[a]:bounds[a+1] of
    j (neighbour index) and r0 (reference bond vectors). Returns (d2min (N,), F (N, 3, 3)), NaN where
    an atom has fewer than min_neighbors neighbours or the fit is singular.
    """
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    out = np.full(len(positions), np.nan)
    F = np.full((len(positions), 3, 3), np.nan)
    _kernels.d2min(positions, np.ascontiguousarray(box, dtype=np.float64),
                   np.ascontiguousarray(bounds, dtype=np.int64), np.ascontiguousarray(j, dtype=np.int64),
                   np.ascontiguousarray(r0, dtype=np.float64), min_neighbors, out, F)
    return out, F


def em_two_gaussians(X, means, sigmas, weights, sigma_floor, n_iter, workers=None):
    """
    n_iter EM iterations of a mixture of two isotropic Gaussians, independently for every item of
    X (M, T, D), started from means (M, 2, D), sigmas (M, 2) and weights (M, 2); a sigma stays
    >= sigma_floor (M,). The items are divided among `workers` threads (None = all CPU cores available
    to the process). Returns (means, sigmas, weights, loglik (M,), labels (M, T) int64).
    """
    if not hasattr(_kernels, "em_two_gaussians"):
        raise ImportError("the compiled C kernels are older than _kernels.c: run  pip install -e .  in the project root")
    X = np.ascontiguousarray(X, dtype=np.float64)
    M, T, D = X.shape
    means = np.array(means, dtype=np.float64, order="C")        # copies: the C code updates them in place
    sigmas = np.array(sigmas, dtype=np.float64, order="C")
    weights = np.array(weights, dtype=np.float64, order="C")
    sigma_floor = np.ascontiguousarray(sigma_floor, dtype=np.float64)
    if (means.shape, sigmas.shape, weights.shape, sigma_floor.shape) != ((M, 2, D), (M, 2), (M, 2), (M,)):
        raise ValueError("expected means (M, 2, D), sigmas (M, 2), weights (M, 2) and sigma_floor (M,)")
    loglik = np.full(M, -np.inf)
    labels = np.zeros((M, T), dtype=np.int64)
    if not workers:
        workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = max(1, workers)
    chunk = max(1, M // (4 * workers))                          # several per thread: evens out their load

    def fit(first):
        b = slice(first, first + chunk)
        _kernels.em_two_gaussians(X[b], means[b], sigmas[b], weights[b], sigma_floor[b], loglik[b], labels[b],
                                  T, D, n_iter)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fit, range(0, M, chunk)))
    return means, sigmas, weights, loglik, labels
