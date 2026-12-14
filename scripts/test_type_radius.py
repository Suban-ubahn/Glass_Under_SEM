# test_type_radius.py
import numpy as np
import ase.io
from ase import Atoms
from ase.data import covalent_radii
from scipy.spatial import cKDTree

from config import TRAJECTORY_FILE, TYPE_TO_Z, VOXEL_EDGE
from cutoffs import SPECIES_RADII, TYPE_TO_RADIUS, PARTIAL_PEAKS
from data_io.trajectory import load_trajectory
from holes.fft import compute_Vcell, create_sphere_kernel

# 1. config chain: LAMMPS type -> Z -> radius -> TYPE_TO_RADIUS
for t, z in TYPE_TO_Z.items():
    assert TYPE_TO_RADIUS[t] == SPECIES_RADII[z], f"type {t} (Z={z}): TYPE_TO_RADIUS != SPECIES_RADII[Z]"
print("1. TYPE_TO_RADIUS[type] == SPECIES_RADII[TYPE_TO_Z[type]]: ok", TYPE_TO_RADIUS)

# 2. the loaded frames: atomic numbers are TYPE_TO_Z of each atom's LAMMPS type
raw = ase.io.read(TRAJECTORY_FILE, format="lammps-dump-text", index="0")
frame = load_trajectory(TRAJECTORY_FILE)[0]
types = frame.arrays["type"]
assert set(np.unique(types)) == set(TYPE_TO_Z), f"types in the file {set(np.unique(types))} != {set(TYPE_TO_Z)}"
assert np.array_equal(frame.numbers, [TYPE_TO_Z[t] for t in types])
assert np.array_equal(types, raw.arrays["type"])
print("2. frame.numbers matches TYPE_TO_Z[type] for every atom: ok")

# 3. independent of the config: the type that the config calls the smaller element must really have the
#    shorter same-type nearest-neighbour distance in the structure itself
L = frame.cell.lengths()
pos = frame.positions % L
nn = {}
for t in TYPE_TO_Z:
    p = pos[types == t]
    d, _ = cKDTree(p, boxsize=L).query(p, k=2)
    nn[t] = np.median(d[:, 1])
by_structure = sorted(nn, key=nn.get)
by_element   = sorted(TYPE_TO_Z, key=lambda t: covalent_radii[TYPE_TO_Z[t]])
print("3. median same-type nearest-neighbour distance:", {t: round(float(v), 3) for t, v in nn.items()})
assert by_structure == by_element, (f"size order from the structure {by_structure} != size order of the elements "
                                    f"{by_element}: TYPE_TO_Z is probably swapped")
print("   size order of types agrees with the element assignment: ok")

# 4. radii order = element size order, and how well the fit reproduces the g(r) peaks
by_radius = sorted(TYPE_TO_Z, key=lambda t: TYPE_TO_RADIUS[t])
assert by_radius == by_element, f"radius order {by_radius} != element size order {by_element}"
for (zi, zj), d in PARTIAL_PEAKS.items():
    print(f"4. pair {zi}-{zj}: g(r) peak {d:.3f}  vs  r_i + r_j = {SPECIES_RADII[zi] + SPECIES_RADII[zj]:.3f}")

# 5. compute_Vcell itself: one atom of one type alone in a box must fill the sphere kernel of ITS radius
box = 40.0
for t in TYPE_TO_Z:
    one = Atoms("H", positions=[[box / 2] * 3], cell=[box] * 3, pbc=True)
    one.arrays["type"] = np.array([t])
    V = compute_Vcell(one, VOXEL_EDGE)                       # default radii, as the pipeline uses them
    n_filled = int((V > 0).sum())
    n_expect = int(create_sphere_kernel(TYPE_TO_RADIUS[t], VOXEL_EDGE).sum())
    volume   = n_filled * VOXEL_EDGE ** 3
    ball     = 4 / 3 * np.pi * TYPE_TO_RADIUS[t] ** 3
    assert V.max() == 1 and n_filled == n_expect, f"type {t}: {n_filled} voxels, kernel of its radius has {n_expect}"
    assert abs(volume / ball - 1) < 0.05, f"type {t}: filled volume {volume:.2f} Å^3 vs sphere {ball:.2f} Å^3"
    others = [int(create_sphere_kernel(r, VOXEL_EDGE).sum()) for u, r in TYPE_TO_RADIUS.items() if u != t]
    assert n_filled not in others, f"type {t} cannot be told apart from another type by its sphere"
    print(f"5. type {t} (Z={TYPE_TO_Z[t]}): radius {TYPE_TO_RADIUS[t]:.3f} Å -> {n_filled} voxels, "
          f"{volume:.2f} Å^3 (sphere {ball:.2f} Å^3): ok")

# 6. mixed box: two atoms of different types, each occupies exactly its own sphere (no type mix-up in the masks)
two = Atoms("H2", positions=[[10, 10, 10], [30, 30, 30]], cell=[box] * 3, pbc=True)
t_a, t_b = list(TYPE_TO_Z)[:2]
two.arrays["type"] = np.array([t_a, t_b])
V = compute_Vcell(two, VOXEL_EDGE)
expect = sum(int(create_sphere_kernel(TYPE_TO_RADIUS[t], VOXEL_EDGE).sum()) for t in (t_a, t_b))
assert int((V > 0).sum()) == expect
half = V.shape[0] // 2
n_a = int((V[:half, :half, :half] > 0).sum())
assert n_a == int(create_sphere_kernel(TYPE_TO_RADIUS[t_a], VOXEL_EDGE).sum()), "atom at (10,10,10) got the wrong sphere"
print("6. two atoms of different types each get their own sphere: ok")

print("\nall checks passed")