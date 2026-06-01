"""
Q-Value Policy Heatmap Visualization.

Renders a 2D heatmap of the Q-table's max-Q value for each grid cell,
showing which areas the agent considers most valuable.

Additionally draws an arrow overlay indicating the greedy action
(argmax Q) at each cell — creating a policy map.

This is a key tool for understanding what the agent has learned:
  - High Q regions → agent prefers to be here
  - Arrow direction → agent's greedy policy at that state
  - Dark regions    → unexplored or dangerous states
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# Action → arrow direction offset
ARROW_DELTA = {
    0: (0,  -0.3),   # UP
    1: (0,   0.3),   # DOWN
    2: (-0.3, 0),    # LEFT
    3: ( 0.3, 0),    # RIGHT
}

CELL_COLORS = {
    0: (0.12, 0.12, 0.12),   # EMPTY
    1: (0.31, 0.31, 0.31),   # WALL
    2: (1.0,  0.39,  0.0),   # LAVA
    3: (0.86, 0.20, 0.20),   # FOOD
    4: (0.20, 1.0,  0.39),   # EXIT
    5: (0.0,  0.78, 0.32),   # SNAKE
    6: (0.71, 0.31, 0.08),   # COOLED
}


def plot_policy_heatmap(
    q_table:    dict,
    grid:       np.ndarray,
    out_path:   str,
    title:      str   = "Learned Policy Heatmap",
    grid_size:  int   = 20,
    show_arrows: bool = True,
) -> None:
    """
    Render a policy heatmap for the Q-learning agent.

    For each grid cell (r, c):
      - Background colour encodes max_a Q(s_rc, a)
      - Arrow encodes argmax_a Q(s_rc, a)

    Args:
        q_table:     Dict mapping state_key → Q-value array.
        grid:        Current grid state (H, W) int array.
        out_path:    Destination file path (.png).
        title:       Plot title.
        grid_size:   Grid width/height (default 20).
        show_arrows: Draw greedy action arrows.
    """
    H, W = grid.shape
    q_vals_map  = np.full((H, W), fill_value=np.nan)
    policy_map  = np.full((H, W), fill_value=-1, dtype=int)

    # Aggregate Q-table: for each (hr, hc) key, collect max/argmax Q
    cell_qs: dict = {}
    for key, qv in q_table.items():
        if len(key) < 2:
            continue
        hr, hc = key[0], key[1]
        if 0 <= hr < H and 0 <= hc < W:
            if (hr, hc) not in cell_qs:
                cell_qs[(hr, hc)] = []
            cell_qs[(hr, hc)].append(qv)

    for (hr, hc), qv_list in cell_qs.items():
        avg_q = np.mean(qv_list, axis=0)
        q_vals_map[hr, hc] = np.max(avg_q)
        policy_map[hr, hc] = int(np.argmax(avg_q))

    # ── Figure ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_facecolor("#0a0a0a")
    fig.patch.set_facecolor("#0a0a0a")

    # Draw grid cells
    for r in range(H):
        for c in range(W):
            cell_type = int(grid[r, c])
            base_color = CELL_COLORS.get(cell_type, (0.12, 0.12, 0.12))
            rect = plt.Rectangle(
                (c, H - 1 - r), 1, 1,
                facecolor=base_color, edgecolor="#1a1a1a", linewidth=0.4
            )
            ax.add_patch(rect)

    # Overlay Q-value heatmap on empty cells
    vmin = np.nanmin(q_vals_map) if not np.all(np.isnan(q_vals_map)) else -1
    vmax = np.nanmax(q_vals_map) if not np.all(np.isnan(q_vals_map)) else  1
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.plasma

    for r in range(H):
        for c in range(W):
            if not np.isnan(q_vals_map[r, c]) and grid[r, c] == 0:
                color = cmap(norm(q_vals_map[r, c]))
                rect = plt.Rectangle(
                    (c, H - 1 - r), 1, 1,
                    facecolor=color, edgecolor="#1a1a1a", linewidth=0.4, alpha=0.85
                )
                ax.add_patch(rect)

    # Draw greedy action arrows
    if show_arrows:
        for r in range(H):
            for c in range(W):
                action = policy_map[r, c]
                if action < 0 or grid[r, c] != 0:
                    continue
                dx, dy = ARROW_DELTA[action]
                cx = c + 0.5
                cy = H - 1 - r + 0.5
                ax.annotate(
                    "", xy=(cx + dx, cy + dy), xytext=(cx, cy),
                    arrowprops=dict(
                        arrowstyle="->", color="white",
                        lw=0.8, mutation_scale=8
                    ),
                )

    # Colorbar
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("max Q(s, a)", color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # Legend for cell types
    legend_patches = [
        mpatches.Patch(facecolor=(1.0, 0.39, 0.0), label="Lava"),
        mpatches.Patch(facecolor=(0.86, 0.20, 0.20), label="Food"),
        mpatches.Patch(facecolor=(0.20, 1.0, 0.39), label="Exit"),
        mpatches.Patch(facecolor=(0.31, 0.31, 0.31), label="Wall"),
    ]
    ax.legend(handles=legend_patches, loc="upper right",
              facecolor="#1a1a1a", labelcolor="white", fontsize=9)

    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, color="white", fontsize=14, fontweight="bold", pad=12)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓ Policy heatmap → {out_path}")
