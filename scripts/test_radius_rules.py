# test_radius_rules.py -- run from the project root:  python test_radius_rules.py
#
# For every dataset in config.DATASETS whose trajectory file exists, compares three rules for the sphere radii of the
# FFT hole finder (holes/fft.py):
#   current  : least squares r_i + r_j = g(r) first peak over all species pairs  (utils.fit_species_radii)
#   opt 3    : radii proportional to the Voronoi-volume radius of each species, R_s = (3 V_s / 4 pi)^(1/3);
#              r_s = kappa * R_s, kappa fitted to the same g(r) peaks, all pairs weighted equally
#   opt 1+3  : same Voronoi ratio, but kappa fitted only to the pairs that are real contacts, weighted by the share of
#              nearest-neighbour bonds of that pair
# and prints radii, how well each reproduces the g(r) peaks, and the hole counts of the first N_FRAMES frames.

import os
import time
from collections import Counter

import numpy as np
import ase.io
from scipy.spatial import ConvexHull, Voronoi, cKDTree

from config import DATASETS, VOXEL_EDGE
from holes.fft import compute_Vcell, compute_Vloch, find_hole_peaks
from utils import fit_species_radii, get_cached_partial_cutoffs

N_FRAMES = 20     # frames (the first ones of the file) the hole counts are taken over
N_STRUCT = 3      # of these, the frames used for the Voronoi volumes and the nearest-neighbour shares
MARGIN   = 6.0    # Å of periodic images kept around the cell for the Voronoi tessellation


def wrapped(atoms):
    L = atoms.cell.lengths()                      # orthogonal cell, as in compute_Vcell and the C kernels
    pos = atoms.positions % L
    return np.where(pos >= L, 0.0, pos), L


def voronoi_volumes(atoms):
    """Periodic Voronoi cell volume of every atom (Å^3)."""
    pos, L = wrapped(atoms)
    parts = [pos]                                 # the real atoms first, so that point index == atom index
    for s in np.ndindex(3, 3, 3):
        s = np.array(s) - 1
        if not s.any():
            continue
        p = pos + s * L
        parts.append(p[np.all((p > -MARGIN) & (p < L + MARGIN), axis=1)])
    vor = Voronoi(np.concatenate(parts))
    vol = np.empty(len(pos))
    for a in range(len(pos)):
        region = vor.regions[vor.point_region[a]]
        if len(region) == 0 or -1 in region:
            raise RuntimeError("open Voronoi cell: increase MARGIN")
        vol[a] = ConvexHull(vor.vertices[region]).volume
    total, box = vol.sum(), float(np.prod(L))
    if abs(total / box - 1) > 0.01:
        raise RuntimeError(f"Voronoi volumes add up to {total:.1f} Å^3, the cell is {box:.1f} Å^3")
    return vol


def nn_shares(atoms, zs):
    """{(z_i, z_j): share of all atoms whose nearest neighbour makes that species pair} (z_i <= z_j)."""
    pos, L = wrapped(atoms)
    _, j = cKDTree(pos, boxsize=L).query(pos, k=2)
    count = Counter(tuple(sorted((int(a), int(b)))) for a, b in zip(zs, zs[j[:, 1]]))
    return {pair: n / len(pos) for pair, n in count.items()}


def voronoi_scaled_radii(R, peaks, weights):
    """r_z = kappa * R_z, kappa = least squares of  d_ij ~ kappa (R_i + R_j)  with the given pair weights."""
    S = {pair: R[pair[0]] + R[pair[1]] for pair in peaks}
    kappa = (sum(weights.get(p, 0.0) * peaks[p] * S[p] for p in peaks)
             / sum(weights.get(p, 0.0) * S[p] ** 2 for p in peaks))
    return {z: float(kappa * R[z]) for z in R}


def hole_stats(frames, type_to_radius):
    counts, occupied = [], []
    for atoms in frames:
        Vcell = compute_Vcell(atoms, VOXEL_EDGE, type_to_radius=type_to_radius)
        counts.append(len(find_hole_peaks(compute_Vloch(Vcell, VOXEL_EDGE))[0]))
        occupied.append(float((Vcell > 0).mean()))
    return np.array(counts), np.array(occupied)


def compare(name, cfg):
    path, type_to_z = cfg["trajectory_file"], dict(cfg["type_to_z"])
    window = tuple(cfg.get("peak_search_window", (2.0, 4.0)))
    print(f"\n{'=' * 78}\n{name}   ({path})\n{'=' * 78}")
    frames = ase.io.read(path, format="lammps-dump-text", index=f"0:{N_FRAMES}")
    zs = np.array([type_to_z[t] for t in frames[0].arrays["type"]])
    for atoms in frames:
        atoms.set_atomic_numbers([type_to_z[t] for t in atoms.arrays["type"]])
    peaks = get_cached_partial_cutoffs(path, type_to_z, window)["peak"]

    t0 = time.time()
    chosen = sorted({0, len(frames) // 2, len(frames) - 1})[:N_STRUCT]
    volumes = np.mean([voronoi_volumes(frames[k]) for k in chosen], axis=0)
    shares = {}
    for k in chosen:
        for pair, s in nn_shares(frames[k], zs).items():
            shares[pair] = shares.get(pair, 0.0) + s / len(chosen)
    R = {int(z): float((3 * volumes[zs == z].mean() / (4 * np.pi)) ** (1 / 3)) for z in np.unique(zs)}
    print(f"Voronoi + nearest-neighbour statistics of frames {chosen}: {time.time() - t0:.0f} s")
    print("mean Voronoi volume per species (Å^3):", {z: round(float(volumes[zs == z].mean()), 2) for z in R})
    print("nearest-neighbour bond share per pair:", {p: round(s, 3) for p, s in sorted(shares.items())})

    rules = {
        "current": fit_species_radii(peaks),
        "opt 3": voronoi_scaled_radii(R, peaks, {p: 1.0 for p in peaks}),
        "opt 1+3": voronoi_scaled_radii(R, peaks, shares),
    }

    print("\nlegend")
    print("  current : least squares r_i + r_j = g(r) first peak over all pairs (utils.fit_species_radii) -- the rule in the code now")
    print("  opt 3   : r_s = kappa * Voronoi radius of species s; kappa fitted to the g(r) peaks of all pairs, equal weights")
    print("  opt 1+3 : r_s = kappa * Voronoi radius of species s; kappa fitted to the contact pairs only, weighted by their")
    print("            share of nearest-neighbour bonds")

    names = list(rules)
    species = sorted(R)
    ref, others = names[0], names[1:]
    pairs_cmp = [(others[0], ref), (others[1], ref), (others[1], others[0])]     # (rule, minus this rule)
    print(f"\nradii (Å), and their deviation from the rule in the code now ({ref}); last column: opt 1+3 vs. opt 3")
    print(f"{'':<9s}{'':>{9 * len(names)}s}   |" + "".join(f"{a + ' - ' + b:>20s}" for a, b in pairs_cmp))
    print(f"{'species':<9s}" + "".join(f"{r:>9s}" for r in names) + "   |" + "".join(f"{'Å':>10s}{'%':>10s}" for _ in pairs_cmp))
    for z in species:
        print(f"Z={z:<7d}" + "".join(f"{rules[r][z]:9.3f}" for r in names) + "   |"
              + "".join(f"{rules[a][z] - rules[b][z]:+10.3f}{100 * (rules[a][z] / rules[b][z] - 1):+9.1f}%" for a, b in pairs_cmp))
    if len(species) > 1:
        big, small = max(species, key=lambda z: rules[ref][z]), min(species, key=lambda z: rules[ref][z])
        print(f"radius ratio r(Z={big}) / r(Z={small}) (the larger / smaller species of the current rule):  "
              + "   ".join(f"{r}: {rules[r][big] / rules[r][small]:.3f}" for r in names))

    pairs = sorted(peaks)
    dev = {r: {p: rules[r][p[0]] + rules[r][p[1]] - peaks[p] for p in pairs} for r in names}
    w = np.array([shares.get(p, 0.0) for p in pairs])
    print("\n" + " " * 18 + "r_i + r_j of each rule (Å)" + " " * 8 + "|  deviation r_i + r_j - g(r) peak (Å)")
    print(f"{'pair':<9s}{'g(r) peak':>9s}  " + "".join(f"{r:>9s}" for r in names) + "   |" + "".join(f"{r:>9s}" for r in names))
    for p in pairs:
        print(f"{p[0]:>3d}-{p[1]:<4d}{peaks[p]:>9.3f}  " + "".join(f"{rules[r][p[0]] + rules[r][p[1]]:9.3f}" for r in names)
              + "   |" + "".join(f"{dev[r][p]:+9.3f}" for r in names))
    pad = " " * (9 + 9 + 2 + 9 * len(names)) + "   |"
    d = {r: np.array([dev[r][p] for p in pairs]) for r in names}
    print("-" * (len(pad) + 9 * len(names)))
    print(f"{'rms, all pairs equally':<{len(pad) - 1}s}|" + "".join(f"{np.sqrt(np.mean(d[r] ** 2)):9.3f}" for r in names))
    print(f"{'rms, weighted by NN share':<{len(pad) - 1}s}|" + "".join(f"{np.sqrt(np.sum(w * d[r] ** 2) / w.sum()):9.3f}" for r in names))
    print(f"{'max |deviation|':<{len(pad) - 1}s}|" + "".join(f"{np.abs(d[r]).max():9.3f}" for r in names))

    results = {r: hole_stats(frames, {t: rad[z] for t, z in type_to_z.items()}) for r, rad in rules.items()}
    print("\nholes per frame (FFT finder, holes/fft.py)")
    print("frame  " + "  ".join(f"{r:>9s}" for r in rules))
    for t in range(len(frames)):
        print(f"{t:5d}  " + "  ".join(f"{results[r][0][t]:9d}" for r in rules))
    print("\nsummary" + " " * 10 + "  ".join(f"{r:>9s}" for r in rules))
    for label, fn in (("mean holes", lambda c, o: f"{c.mean():9.1f}"), ("min holes", lambda c, o: f"{c.min():9d}"),
                      ("frames with 0", lambda c, o: f"{(c == 0).sum():9d}"),
                      ("voxels occupied", lambda c, o: f"{100 * o.mean():8.1f}%")):
        print(f"{label:<17s}" + "  ".join(fn(*results[r]) for r in rules))


if __name__ == "__main__":
    for name, cfg in DATASETS.items():
        if os.path.exists(cfg["trajectory_file"]):
            compare(name, cfg)
        else:
            print(f"\n{name}: {cfg['trajectory_file']} not found, skipped")