# =============================================================
# scripts/analyze_mass_dependence.py
#
# Numerical checks of the analytic mass-dependence argument:
#   1. frame-to-frame step size  <|du|^2>   ~ 1/m        (dynamics)
#   2. mean-squared displacement <|u|^2>    ~ k_B T/k    (statics, no m)
#   3. MSD ratio vs. window length (ballistic -> equilibrium crossover)
#   4. softness == MSD (top soft modes carry ~all the variance)
#   5. D^2_min = (thermal baseline) + (edge effect of the mean-structure reference) + (excess), per element
#
# The results are printed and plotted; the plots go to outputs/analyze_mass_dependence_<tag>/ (see utils.get_output_dir()).
# =============================================================

import os

import numpy as np
from ase.neighborlist import neighbor_list

from analysis.soft_modes.modes import modes_from_displacements
from analysis.soft_modes.element_stats import print_element_table
from cutoffs import CUTOFF_DICT
from data_io.trajectory import load_trajectory
from analysis.d2min.compute import compute_d2min
from analysis.soft_modes.source import thermal_baseline_series
from utils import get_output_dir, unwrap_positions, compute_displacements
from visualization.plot import (
    plot_mass_element_quantities, plot_msd_ratio_vs_window, plot_soft_mode_variance_share, plot_d2min_decomposition,
)

OUTPUT_DIR = get_output_dir()

trajectory = load_trajectory()
atoms0 = trajectory[0]
elements = np.array(atoms0.get_chemical_symbols())
masses = atoms0.get_masses()
species = list(np.unique(elements))
species_by_mass = sorted(species, key=lambda el: masses[elements == el][0])   # lightest first; the ratios below (binary systems) are light / heavy

positions = np.array([a.positions for a in trajectory])
box = np.array([a.cell.array.diagonal() for a in trajectory])
unwrapped = unwrap_positions(positions, box)
u, mean_positions = compute_displacements(unwrapped)        # (T, N, 3)


def by_el(x):
    return {el: float(np.nanmean(x[elements == el])) for el in species}


msd = (u ** 2).sum(-1).mean(0)                                # <|u_i|^2>
step = (np.diff(unwrapped, axis=0) ** 2).sum(-1).mean(0)      # <|du_i|^2> per frame

i_idx, j_idx = neighbor_list("ij", atoms0, CUTOFF_DICT)
cn = np.bincount(i_idx, minlength=len(atoms0))

print("\n-- 1/2. mass vs. statics/dynamics (last row = light/heavy ratio, binary systems) --")
quantities = {
    "mass": masses,
    "du2 [1e-3]": step * 1e3,
    "u2 [1e-2]": msd * 1e2,
    "CN": cn.astype(float),
    "u2*CN [1e-2]": msd * cn * 1e2,
}
table = {el: {name: by_el(x)[el] for name, x in quantities.items()} for el in species}
if len(species) == 2:
    light, heavy = species_by_mass
    table[f"{light}/{heavy}"] = {name: table[light][name] / table[heavy][name] for name in quantities}
print_element_table(table)
print("  (du2 = <|du|^2> per frame, u2 = <|u|^2> in A^2, CN = coordination number)")
binary = len(species) == 2
plot_mass_element_quantities(
    {el: table[el] for el in species},
    ratio=table[f"{species_by_mass[0]}/{species_by_mass[1]}"] if binary else None,
    ratio_label=f"{species_by_mass[0]}/{species_by_mass[1]}" if binary else None,
    save_path=os.path.join(OUTPUT_DIR, "element_quantities.png"))

if len(species) == 2:
    light, heavy = species_by_mass
    print(f"\n-- 3. MSD ratio {light}/{heavy} vs. window length --")
    window_lengths, msd_ratios = [], []
    for T in (10, 20, 40, 70, len(trajectory)):
        uT, _ = compute_displacements(unwrapped[:T])
        m = (uT ** 2).sum(-1).mean(0)
        print(f"  first {T:3d} frames: {light}/{heavy} = {m[elements==light].mean() / m[elements==heavy].mean():.2f}")
        window_lengths.append(T)
        msd_ratios.append(m[elements==light].mean() / m[elements==heavy].mean())
    mass_ratio = masses[elements==heavy][0] / masses[elements==light][0]
    print(f"  (m_{heavy}/m_{light} = {mass_ratio:.2f})")
    plot_msd_ratio_vs_window(window_lengths, msd_ratios, light, heavy, mass_ratio,
                             save_path=os.path.join(OUTPUT_DIR, "msd_ratio_vs_window.png"))

print("\n-- 4. variance carried by the softest modes --")
lam = modes_from_displacements(u, n_modes=100)["eigenvalues"]
print(f"  top 5 modes: {lam[:5].sum() / lam.sum():.2f}, top 20 modes: {lam[:20].sum() / lam.sum():.2f} of total variance")
plot_soft_mode_variance_share(lam, marks=(5, 20), save_path=os.path.join(OUTPUT_DIR, "soft_mode_variance.png"))

print("\n-- 5. D^2_min (last frame) = thermal baseline (n-3)<|d|^2> + edge effect + excess --")
atoms_ref = atoms0.copy()
atoms_ref.positions = mean_positions
d2min, _ = compute_d2min(atoms_ref, trajectory[-1], cutoff=CUTOFF_DICT)
rel = ((u[:, j_idx] - u[:, i_idx]) ** 2).sum(-1).mean(0)       # <|u_j - u_i|^2> per pair
baseline = (cn - 3) * np.bincount(i_idx, weights=rel, minlength=len(atoms0)) / cn
# The last frame is an edge frame of the mean-structure reference: its D^2_min is raised by the predicted edge effect
# (config.D2MIN_EDGE_CORRECTION; analysis/d2min/compute.py, mean_reference_edge_profile), 0 if that is switched off.
edge = thermal_baseline_series(trajectory, i_idx, j_idx, cn, elements, reference="mean")[-1] - baseline
d2min_table = {
    el: {"D2min": by_el(d2min)[el], "baseline": by_el(baseline)[el], "edge": by_el(edge)[el],
         "excess": by_el(d2min)[el] - by_el(baseline)[el] - by_el(edge)[el],
         "D2min/CN [1e-2]": by_el(d2min / cn)[el] * 1e2}
    for el in species
}
print_element_table(d2min_table)
plot_d2min_decomposition(d2min_table, save_path=os.path.join(OUTPUT_DIR, "d2min_decomposition.png"))
