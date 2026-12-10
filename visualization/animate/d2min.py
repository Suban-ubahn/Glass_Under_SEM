# =============================================================
# visualization/animate/d2min.py
# (split out of the old 1300-line visualization/animate.py;
#  `from visualization.animate import <name>` still works)
# =============================================================

import numpy as np
from utils import get_output_dir, animation_max_frames
OUTPUT_DIR = get_output_dir()
import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from holes.fft import compute_Vcell, compute_Vloch, find_hole_peaks, voxel_to_position
from graph.build import atoms_to_pyg
from graph.defects import (
    compute_degrees,
    classify_defects_statistical,
    build_defect_subgraph,
    get_connected_components,
)
from config import VOXEL_EDGE, DEFECT_K, ANIMATION_FPS, ANIMATION_SLOW_FPS
from cutoffs import CUTOFF_DICT
from analysis.d2min.compute import (
    compute_d2min,
    d2min_consecutive_trajectory,
    d2min_trajectory,
    mean_structure_positions,
)


def _d2min_for_movie(trajectory, cutoff):
    """
    D^2_min (relative to the mean structure of the WHOLE trajectory) of the first config.ANIMATION_MAX_SECONDS
    seconds of frames, for a movie.

    Returns (d2min_series, frame_indices, d2min_last): d2min_last is the field of the last frame of the trajectory,
    which fixes the colour scale (so the scale does not depend on how many frames are animated). The frames after
    the animated ones are not computed, only that last one.
    """
    n = animation_max_frames()
    if len(trajectory) <= n:
        series, idx = d2min_trajectory(trajectory, t0=0, frame_step=1, cutoff=cutoff)
        return series, idx, series[-1]
    ref = mean_structure_positions(trajectory)
    series, idx = d2min_trajectory(trajectory, t0=0, frame_step=1, cutoff=cutoff,
                                   reference_positions=ref, max_frames=n)
    atoms_ref = trajectory[0].copy()
    atoms_ref.positions = ref
    return series, idx, compute_d2min(atoms_ref, trajectory[-1], cutoff=cutoff)[0]


def animate_d2min_2d(trajectory, cutoff=CUTOFF_DICT, save_path=None):
    """
    Animate atoms at their actual (x, y) positions each frame,
    colored by D^2_min relative to the mean structure.

    For every frame t, D^2_min is calculated between the mean
    structure of the trajectory and frame t.

    The color scale is fixed using the 99th percentile of the
    final-frame D^2_min values, so the final animation frame
    corresponds directly to the static d2min_map.png.

    Only the first config.ANIMATION_MAX_SECONDS seconds of movie are made
    (from frame 0 on); the mean structure and the colour scale still come
    from the whole trajectory.
    """
    if save_path is None:
        save_path = os.path.join(
            OUTPUT_DIR,
            "d2min_dynamics_2d.mp4"
        )

    print("Creating D^2_min 2D animation")

    # Calculate D^2_min relative to the mean structure for the frames that are animated.
    d2min_series, frame_indices, d2min_last = _d2min_for_movie(trajectory, cutoff)

    # Fixed colour scale based on the final frame.
    vmax = np.nanpercentile(d2min_last, 99)

    cmap = cm.inferno
    norm = mcolors.Normalize(vmin=0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(7, 6))

    sm = cm.ScalarMappable(
        cmap=cmap,
        norm=norm
    )
    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=ax
    )
    cbar.set_label(
        "D²_min (A²)",
        fontsize=9
    )

    cell = trajectory[0].cell.lengths()

    def update(i):
        frame = frame_indices[i]
        # print(f"Updating animation frame {frame}")
        
        ax.clear()
        pos = trajectory[frame].positions
        d2min = d2min_series[i]

        ax.scatter(
            pos[:, 0],
            pos[:, 1],
            c=d2min,
            cmap=cmap,
            norm=norm,
            s=14
        )
        ax.set_xlim(0, cell[0])
        ax.set_ylim(0, cell[1])
        ax.set_xlabel("x (A)")
        ax.set_ylabel("y (A)")

        ax.set_title(
            f"D²_min relative to the mean structure (Frame {frame})"
        )
        ax.set_aspect("equal")

    ani = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=100
    )
    ani.save(
        save_path,
        fps=ANIMATION_FPS,
        dpi=150
    )
    print(f"Saved: {save_path}")

    plt.close(fig)


def animate_d2min_2d_cumulative(trajectory, cutoff=CUTOFF_DICT, save_path=None):
    """
    Animate atoms at their actual (x, y) positions each frame,
    colored by the CUMULATIVE D^2_min each atom has accumulated up
    to that frame. Since D^2_min >= 0 always, this cumulative value
    only ever grows — atoms brighten over the animation as they
    accumulate non-affine (flow-unit-like) rearrangement, rather
    than flickering between D^2_min's step-to-step value.

    The color scale (0 to the 99th percentile of the FINAL frame's
    cumulative value) is fixed for the whole animation, so growth
    is directly visible as atoms brightening — not an artifact of
    the colorbar rescaling itself frame to frame.

    Only the first config.ANIMATION_MAX_SECONDS seconds of movie are made,
    so "final frame" is the last animated one.
    """
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, "d2min_dynamics_2d.mp4")
    print("Creating D^2_min 2D animation")

    trajectory = trajectory[:animation_max_frames()]    # only as many frames as the movie is long
    d2min_series, cumulative = d2min_consecutive_trajectory(trajectory, cutoff)

    vmax = np.nanpercentile(cumulative[-1], 99)
    cmap = cm.inferno
    norm = mcolors.Normalize(vmin=0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(7, 6))
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("Cumulative D^2_min (A^2)", fontsize=9)

    cell = trajectory[0].cell.lengths()

    def update(frame):
        # print(f"Updating animation frame {frame}")
        ax.clear()
        pos = trajectory[frame].positions
        ax.scatter(pos[:, 0], pos[:, 1], c=cumulative[frame],
                   cmap=cmap, norm=norm, s=14)
        ax.set_xlim(0, cell[0]); ax.set_ylim(0, cell[1])
        ax.set_xlabel("x (A)"); ax.set_ylabel("y (A)")
        ax.set_title(f"Cumulative D^2_min (Frame {frame})")
        ax.set_aspect("equal")

    ani = FuncAnimation(fig, update, frames=len(trajectory), interval=100)
    ani.save(save_path, fps=ANIMATION_FPS, dpi=150)
    print(f"Saved: {save_path}")


def animate_d2min_3d(
    trajectory,
    cutoff=CUTOFF_DICT,
    save_path=None,
    elev=20,
    azim=45
):
    """
    Animate atoms in 3D at their real (x, y, z) positions,
    colored by D^2_min relative to the mean structure.

    For every frame t, D^2_min is calculated between the mean
    structure of the trajectory and frame t.

    The color scale is fixed using the 99th percentile of the
    final-frame D^2_min values.

    Only the first config.ANIMATION_MAX_SECONDS seconds of movie are made
    (from frame 0 on); the mean structure and the colour scale still come
    from the whole trajectory.
    """
    if save_path is None:
        save_path = os.path.join(
            OUTPUT_DIR,
            "d2min_dynamics_3d.mp4"
        )

    print("Creating D^2_min 3D animation")

    # Calculate D^2_min relative to the mean structure for the frames that are animated.
    d2min_series, frame_indices, d2min_last = _d2min_for_movie(trajectory, cutoff)

    # Fixed colour scale based on the final frame.
    vmax = np.nanpercentile(d2min_last, 99)

    cmap = cm.inferno
    norm = mcolors.Normalize(vmin=0, vmax=vmax)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(
        111,
        projection="3d"
    )
    sm = cm.ScalarMappable(
        cmap=cmap,
        norm=norm
    )
    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=ax,
        shrink=0.7,
        pad=0.1
    )
    cbar.set_label(
        "D²_min (A²)",
        fontsize=9
    )
    cell = trajectory[0].cell.lengths()

    def update(i):
        frame = frame_indices[i]

        # print(f"Updating animation frame {frame}")

        ax.clear()

        pos = trajectory[frame].positions
        d2min = d2min_series[i]

        ax.scatter(
            pos[:, 0],
            pos[:, 1],
            pos[:, 2],
            c=d2min,
            cmap=cmap,
            norm=norm,
            s=10,
            alpha=0.8
        )
        ax.set_xlim(0, cell[0])
        ax.set_ylim(0, cell[1])
        ax.set_zlim(0, cell[2])

        ax.set_xlabel("x (A)")
        ax.set_ylabel("y (A)")
        ax.set_zlabel("z (A)")

        ax.set_title(
            f"D²_min relative to the mean structure (Frame {frame})"
        )
        ax.view_init(
            elev=elev,
            azim=azim
        )
    ani = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=100
    )
    ani.save(
        save_path,
        fps=ANIMATION_SLOW_FPS,
        dpi=150
    )
    print(f"Saved: {save_path}")

    plt.close(fig)


def animate_d2min_3d_cumulative(trajectory, cutoff=CUTOFF_DICT, save_path=None,
                      elev=20, azim=45):
    """
    Same idea as animate_d2min_2d, but atoms are shown at their real
    (x, y, z) positions each frame instead of a z-integrated 2D
    projection — see plot_d2min_map_3d's docstring for why that
    matters (the 2D version can hide real 3D localization behind
    overlapping points along the viewing axis).
    Only the first config.ANIMATION_MAX_SECONDS seconds of movie are made.
    """
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, "d2min_dynamics_3d.mp4")
    print("Creating D^2_min 3D animation")

    trajectory = trajectory[:animation_max_frames()]    # only as many frames as the movie is long
    d2min_series, cumulative = d2min_consecutive_trajectory(trajectory, cutoff)

    vmax = np.nanpercentile(cumulative[-1], 99)
    cmap = cm.inferno
    norm = mcolors.Normalize(vmin=0, vmax=vmax)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.1)
    cbar.set_label("Cumulative D^2_min (A^2)", fontsize=9)

    cell = trajectory[0].cell.lengths()

    def update(frame):
        # print(f"Updating animation frame {frame}")
        ax.clear()
        pos = trajectory[frame].positions
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=cumulative[frame],
                   cmap=cmap, norm=norm, s=10, alpha=0.8)
        ax.set_xlim(0, cell[0]); ax.set_ylim(0, cell[1]); ax.set_zlim(0, cell[2])
        ax.set_xlabel("x (A)"); ax.set_ylabel("y (A)"); ax.set_zlabel("z (A)")
        ax.set_title(f"Cumulative D^2_min (Frame {frame})")
        ax.view_init(elev=elev, azim=azim)

    ani = FuncAnimation(fig, update, frames=len(trajectory), interval=100)
    ani.save(save_path, fps=ANIMATION_FPS, dpi=150)
    print(f"Saved: {save_path}")


def animate_d2min_defects_overlay_3d(
    trajectory,
    cutoff=CUTOFF_DICT,
    graph_cutoff=CUTOFF_DICT,
    k=DEFECT_K,
    save_path=None,
    elev=20,
    azim=45,
):
    """
    3D animation overlaying D^2_min relative to the mean structure with defect
    clusters and their bonds.

    Non-defect atoms are shown very faintly in the background so that
    defect clusters remain visually prominent.

    D^2_min:
        - fixed reference = mean structure of the trajectory
        - color scale fixed using the 99th percentile of the final frame
        - shown with the Blues colormap

    Defect clusters:
        - re-detected independently in every frame
        - cluster atoms and bonds shown on top
        - color represents cluster size
        - fixed color scale across the whole trajectory
        - shown with the Reds colormap

    `cutoff` is used for the D^2_min affine fit.
    `graph_cutoff` is used for building the defect graph.

    Only the first config.ANIMATION_MAX_SECONDS seconds of movie are made
    (from frame 0 on); the mean structure and the D^2_min colour scale still
    come from the whole trajectory, the defect scale from the animated frames.
    """

    if save_path is None:
        save_path = os.path.join(
            OUTPUT_DIR,
            "d2min_defects_overlay_3d.mp4"
        )

    print("Creating D^2_min / defects overlay animation")

    # ------------------------------------------------------------
    # D^2_min relative to the mean structure
    # ------------------------------------------------------------

    d2min_series, frame_indices, d2min_last = _d2min_for_movie(trajectory, cutoff)

    # ------------------------------------------------------------
    # Precompute defect clusters for every frame
    # ------------------------------------------------------------

    all_cluster_data = []
    all_sizes = []

    for frame in frame_indices:
        atoms = trajectory[frame]

        # Build graph with the graph-specific cutoff
        g = atoms_to_pyg(atoms, graph_cutoff)
        degrees = compute_degrees(g)
        Z = g.x.view(-1)

        # Statistical defect classification
        defects = classify_defects_statistical(degrees, Z, k=k)

        # Build graph containing only defect atoms
        subgraph, _ = build_defect_subgraph(g, defects, cutoff=graph_cutoff)

        if subgraph is None:
            all_cluster_data.append([])
            continue

        pos = subgraph.pos.cpu().numpy()
        edge_index = subgraph.edge_index.cpu().numpy()
        components = get_connected_components(edge_index, pos.shape[0])

        frame_clusters = []

        for comp in components:
            comp = np.array(comp)

            size = len(comp)
            all_sizes.append(size)
            mask_edges = (np.isin(edge_index[0], comp) & np.isin(edge_index[1], comp))

            frame_clusters.append(
                (
                    pos[comp],
                    edge_index[:, mask_edges],
                    comp,
                    size,
                )
            )

        all_cluster_data.append(frame_clusters)

    # ------------------------------------------------------------
    # Colour scales
    # ------------------------------------------------------------

    # D^2_min scale: based on final frame
    vmax_d2min = np.nanpercentile(d2min_last, 99)
    cmap_d2min = cm.Blues
    norm_d2min = mcolors.Normalize(vmin=0, vmax=vmax_d2min)

    # Cluster-size scale: fixed over complete trajectory
    size_vmin = min(all_sizes) if all_sizes else 1
    size_vmax = max(all_sizes) if all_sizes else 2

    cmap_cluster = cm.Reds
    norm_cluster = mcolors.Normalize(vmin=size_vmin, vmax=size_vmax)

    # ------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot( 111, projection="3d")

    # D^2_min colorbar
    sm_d2min = cm.ScalarMappable( cmap=cmap_d2min, norm=norm_d2min)
    sm_d2min.set_array([])

    cbar1 = fig.colorbar( sm_d2min, ax=ax, shrink=0.6, pad=0.05)

    cbar1.set_label("D²_min (A²)", fontsize=9)

    # Defect cluster size colorbar
    sm_cluster = cm.ScalarMappable(cmap=cmap_cluster, norm=norm_cluster)
    sm_cluster.set_array([])

    cbar2 = fig.colorbar(sm_cluster, ax=ax, shrink=0.6, pad=0.12)
    cbar2.set_label("Defect cluster size (atoms)", fontsize=9)

    # ------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="gray",
            markeredgecolor="none",
            markersize=5,
            alpha=0.25,
            label="Non-defect atoms",
        ),

        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=cmap_cluster(0.8),
            markeredgecolor="black",
            markersize=8,
            label="Defect atoms",
        ),

        Line2D(
            [0],
            [0],
            color=cmap_cluster(0.8),
            linewidth=1.5,
            label="Defect cluster bonds",
        ),
    ]

    # ------------------------------------------------------------
    # Fixed simulation-cell limits
    # ------------------------------------------------------------

    cell = trajectory[0].cell.lengths()

    # ------------------------------------------------------------
    # Animation update
    # ------------------------------------------------------------

    def update(i):
        frame = frame_indices[i]

        ax.clear()

        atoms = trajectory[frame]
        pos = atoms.positions
        d2min = d2min_series[i]

        # --------------------------------------------------------
        # Background: all atoms, extremely faint
        # --------------------------------------------------------

        ax.scatter(
            pos[:, 0],
            pos[:, 1],
            pos[:, 2],
            c=d2min,
            cmap=cmap_d2min,
            norm=norm_d2min,
            s=20,
            alpha=0.1,
            edgecolors="none",
        )

        # --------------------------------------------------------
        # Defect clusters: draw prominently on top
        # --------------------------------------------------------

        for cluster_pos, edges, comp, size in all_cluster_data[i]:

            color = cmap_cluster(norm_cluster(size))

            # Cluster atoms
            ax.scatter(
                cluster_pos[:, 0],
                cluster_pos[:, 1],
                cluster_pos[:, 2],
                s=35,
                color=color,
                edgecolors="black",
                linewidths=0.5,
                alpha=0.95,
            )

            # Cluster bonds
            for a, b in edges.T:
                p1 = cluster_pos[np.where(comp == a)[0][0]]
                p2 = cluster_pos[np.where(comp == b)[0][0]]

                ax.plot(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    [p1[2], p2[2]],
                    color=color,
                    linewidth=2,
                    alpha=1,
                )

        # --------------------------------------------------------
        # Axes
        # --------------------------------------------------------

        ax.set_xlim(0, cell[0])
        ax.set_ylim(0, cell[1])
        ax.set_zlim(0, cell[2])

        ax.set_xlabel("x (A)")
        ax.set_ylabel("y (A)")
        ax.set_zlabel("z (A)")

        ax.set_title(f"D²_min & defect clusters relative to the mean structure " f"(Frame {frame})")

        ax.view_init(elev=elev, azim=azim)

        ax.legend(handles=legend_elements, loc="upper left", fontsize=7)

    # ------------------------------------------------------------
    # Create and save animation
    # ------------------------------------------------------------

    ani = FuncAnimation(fig, update, frames=len(frame_indices), interval=100)
    ani.save(save_path, fps=ANIMATION_FPS, dpi=150)
    print(f"Saved: {save_path}")
    plt.close(fig)


def animate_d2min_holes_overlay_3d(
    trajectory,
    cutoff=CUTOFF_DICT,
    voxel_edge=VOXEL_EDGE,
    save_path=None,
    elev=20,
    azim=45,
):
    """
    3D animation overlaying D^2_min (relative to the mean structure) with FFT
    hole peaks re-detected independently on every frame.

    All atoms are shown very faintly and colored by D^2_min.

    Hole peaks are shown as spheres whose size represents hole
    strength (Vloch). Hole color is kept fixed so that size, rather
    than color, carries the hole-size information.

    Only the first config.ANIMATION_MAX_SECONDS seconds of movie are made
    (from frame 0 on); the mean structure and the D^2_min colour scale still
    come from the whole trajectory, the hole scale from the animated frames.
    """
    if save_path is None:
        save_path = os.path.join(
            OUTPUT_DIR,
            "d2min_holes_overlay_3d.mp4"
        )

    print("Creating D^2_min / holes overlay animation")

    # ------------------------------------------------------------
    # D^2_min relative to the mean structure
    # ------------------------------------------------------------

    d2min_series, frame_indices, d2min_last = _d2min_for_movie(trajectory, cutoff)

    # ------------------------------------------------------------
    # Re-detect holes independently for every frame
    # ------------------------------------------------------------

    all_hole_data = []
    all_strengths = []

    for frame in frame_indices:
        atoms = trajectory[frame]

        Vcell = compute_Vcell(atoms, voxel_edge)
        Vloch = compute_Vloch(Vcell, voxel_edge)

        peak_idx, peak_v = find_hole_peaks(Vloch)
        hole_pos = voxel_to_position(peak_idx, voxel_edge)

        all_hole_data.append((hole_pos, peak_v))

        if len(peak_v) > 0:
            all_strengths.extend(peak_v)

    # ------------------------------------------------------------
    # Colour scales
    # ------------------------------------------------------------

    vmax_d2min = np.nanpercentile(
        d2min_last,
        99
    )

    cmap_d2min = cm.inferno
    norm_d2min = mcolors.Normalize(vmin=0, vmax=vmax_d2min)

    hole_vmin = min(all_strengths) if all_strengths else 0
    hole_vmax = max(all_strengths) if all_strengths else 1

    # Hole colour is now fixed; strength is represented by size.
    hole_color = cm.viridis(0.8)

    # ------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    # D^2_min colourbar
    sm_d2min = cm.ScalarMappable(cmap=cmap_d2min, norm=norm_d2min)
    sm_d2min.set_array([])

    cbar = fig.colorbar(
        sm_d2min,
        ax=ax,
        shrink=0.7,
        pad=0.1
    )
    cbar.set_label("D²_min (A²)", fontsize=9)

    # ------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="gray",
            markeredgecolor="none",
            markersize=5,
            alpha=0.6,
            label="Non-hole atoms (by D²_min)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=hole_color,
            markeredgecolor="black",
            markersize=9,
            label="Hole peaks (size = hole strength)",
        ),
    ]
    cell = trajectory[0].cell.lengths()

    # ------------------------------------------------------------
    # Animation update
    # ------------------------------------------------------------

    def update(i):

        frame = frame_indices[i]
        ax.clear()

        pos = trajectory[frame].positions
        d2min = d2min_series[i]
        hole_pos, peak_v = all_hole_data[i]

        # --------------------------------------------------------
        # Background atoms: very faint
        # --------------------------------------------------------

        ax.scatter(
            pos[:, 0],
            pos[:, 1],
            pos[:, 2],
            c=d2min,
            cmap=cmap_d2min,
            norm=norm_d2min,
            s=8,
            alpha=0.7,
            edgecolors="none",
        )

        # --------------------------------------------------------
        # Hole peaks: spheres with size proportional to strength
        # --------------------------------------------------------

        if len(hole_pos) > 0:

            if hole_vmax > hole_vmin:
                normalized_strength = (
                    (peak_v - hole_vmin)
                    / (hole_vmax - hole_vmin)
                )
            else:
                normalized_strength = np.ones_like(
                    peak_v,
                    dtype=float
                )

            # Marker area scales with hole strength.
            sizes = 25 + 175 * normalized_strength

            ax.scatter(
                hole_pos[:, 0],
                hole_pos[:, 1],
                hole_pos[:, 2],
                s=sizes,
                color=hole_color,
                edgecolors="black",
                linewidths=0.5,
                alpha=0.9,
                marker="o",
            )

        # --------------------------------------------------------
        # Axes
        # --------------------------------------------------------

        ax.set_xlim(0, cell[0])
        ax.set_ylim(0, cell[1])
        ax.set_zlim(0, cell[2])

        ax.set_xlabel("x (A)")
        ax.set_ylabel("y (A)")
        ax.set_zlabel("z (A)")

        ax.set_title(f"D²_min & holes relative to the mean structure " f"(Frame {frame})")

        ax.view_init(elev=elev, azim=azim)
        ax.legend(handles=legend_elements, loc="upper left", fontsize=7)

    ani = FuncAnimation(fig, update, frames=len(frame_indices), interval=100)
    ani.save(save_path, fps=ANIMATION_FPS, dpi=150)
    print(f"Saved: {save_path}")
    plt.close(fig)
