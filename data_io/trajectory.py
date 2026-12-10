# =============================================================
# io/trajectory.py — LAMMPS trajectory loading
#
# Single place for reading the dump file. All other modules
# import load_trajectory() from here instead of calling
# ase.io.read() directly.
# =============================================================

import ase.io
import numpy as np

from config import TRAJECTORY_FILE, TYPE_TO_Z, REMOVE_DRIFT, DRIFT_THRESHOLD_A


def measure_drift(frames):
    """
    Motion of the centre of mass of the whole cell, from the coordinates alone.

    The mass-weighted mean of the minimum-image displacements between consecutive frames, accumulated (so coordinates
    wrapped into the cell are fine, as long as no atom moves half a box length between two frames).

    Returns (T, 3) array (Å): position of the centre of mass in every frame relative to its time average.
    """
    masses = frames[0].get_masses()
    weights = masses / masses.sum()
    com = np.zeros((len(frames), 3))
    previous = frames[0].positions
    for t in range(1, len(frames)):
        atoms = frames[t]
        cell, positions = atoms.cell.array, atoms.positions
        step = (positions - previous) @ np.linalg.inv(cell)          # fractional coordinates
        step -= np.round(step) * atoms.pbc
        com[t] = com[t - 1] + weights @ (step @ cell)
        previous = positions
    return com - com.mean(axis=0)


def remove_drift(frames, threshold=DRIFT_THRESHOLD_A):
    """
    Detect a drift of the whole cell, print its size and direction, and subtract it from the coordinates of every
    frame (in place). Every frame then has its centre of mass at the time-averaged position, so the mean structure
    stays where it was. Without drift (never farther than `threshold` from the mean position) the coordinates are not
    touched.

    Returns (T, 3) array: what measure_drift() found.
    """
    shift = measure_drift(frames)
    farthest = np.linalg.norm(shift, axis=1).max()
    if farthest <= threshold:
        print(f"Drift: none (the centre of mass stays within {farthest:.2g} Å of its mean position, "
              f"threshold {threshold:g} Å); coordinates unchanged.")
        return shift

    t = np.arange(len(shift), dtype=float)
    velocity, offset = np.polyfit(t, shift, 1)                       # straight-line part, per frame
    speed = np.linalg.norm(velocity)
    residual = np.sqrt(np.mean(np.sum((shift - (t[:, None] * velocity + offset)) ** 2, axis=1)))
    total = shift[-1] - shift[0]
    vector = lambda v: "(" + ", ".join(f"{x:+.3f}" for x in v) + ")"
    print(f"Drift detected: from the first to the last frame the centre of mass moves by {vector(total)} Å "
          f"(x, y, z), {np.linalg.norm(total):.3g} Å in total.\n"
          f"  straight-line fit: {speed:.3g} Å per frame, direction {vector(velocity / max(speed, 1e-300))}, "
          f"rms deviation from the line {residual:.2g} Å. Subtracted from every frame.")

    # periodic directions: of all images, the one closest to the atom's place in frame 0 (inside the cell there), so
    # that no atom jumps from one face of the cell to the other between frames
    home = None
    for atoms, d in zip(frames, shift):
        cell, origin = atoms.cell.array, atoms.get_celldisp().ravel()
        fractional = (atoms.positions - d - origin) @ np.linalg.inv(cell)
        if home is None:
            home = fractional - np.floor(fractional) * atoms.pbc
        fractional -= np.round(fractional - home) * atoms.pbc
        atoms.positions = fractional @ cell + origin
    return shift


def load_trajectory(file_path=TRAJECTORY_FILE, index="::1"):
    """
    Load a LAMMPS dump trajectory via ASE.

    Parameters
    ----------
    file_path : str
        Path to the LAMMPS dump file.
    index : str
        ASE index string.
        "::1"  → every frame  (default)
        "::10" → every 10th frame
        "0"    → first frame only
        ":"    → all frames (same as ::1)

    Returns
    -------
    list of ase.Atoms
        One Atoms object per timestep, with REAL atomic numbers set
        (see config.TYPE_TO_Z of the active dataset), not the raw LAMMPS
        dump reader's default. A drift of the whole cell is removed
        (config.REMOVE_DRIFT, remove_drift()); this needs at least two
        frames, a single frame is returned as in the file.

    Note
    ----
    ASE's LAMMPS dump reader sets atoms.numbers to the raw LAMMPS
    type column (1, 2 here) — NOT real atomic numbers. Left
    uncorrected, this silently makes every atom look like hydrogen
    or helium to anything relying on ASE's species-aware machinery
    (e.g. neighbor_list's per-species-pair cutoff dict, or
    get_chemical_symbols()) — no error, just wrong results. Fixed
    here, once, so every caller gets correct atomic numbers
    automatically instead of needing its own ad-hoc correction.
    """
    trajectory = ase.io.read(file_path, format="lammps-dump-text", index=index)

    # ase.io.read returns a single Atoms object for a plain integer index
    # (e.g. index="0"), but a list for slice-style indices (e.g. "::1").
    # Handle both so this fix applies no matter how it's called.
    frames = trajectory if isinstance(trajectory, list) else [trajectory]
    for atoms in frames:
        atoms.set_atomic_numbers([TYPE_TO_Z[t] for t in atoms.arrays["type"]])

    if REMOVE_DRIFT and len(frames) > 1:
        remove_drift(frames)

    return trajectory