"""
Training Curve Visualizations for Lava Escape RL.

Reads CSV logs produced by EpisodeLogger and generates publication-quality
plots comparing:
  - Reward vs Episode (with rolling average)
  - Exit success rate over time
  - Exploration rate (ε) decay
  - Survival time distribution
  - Naive vs Shaped reward comparison (Goodhart's Law demo)

Usage:
    python visualization/plot_curves.py --logs results/logs/
    python visualization/plot_curves.py --compare  # Goodhart comparison
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Style ─────────────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted", font_scale=1.1)
PALETTE = {
    "shaped":          "#4CAF50",
    "naive_food":      "#F44336",
    "naive_survival":  "#FF9800",
    "q_learning":      "#2196F3",
    "dqn":             "#9C27B0",
}


def _rolling(series: pd.Series, window: int = 50) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()


def plot_learning_curves(
    df: pd.DataFrame,
    out_path: str,
    title: str = "Learning Curves",
    window: int = 50,
) -> None:
    """
    4-panel learning curve figure:
      1. Reward vs Episode
      2. Exit Success Rate (rolling)
      3. Exploration Rate ε
      4. Steps per Episode
    """
    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

    # ── Panel 1: Reward ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    for (agent, mode), grp in df.groupby(["agent_type", "reward_mode"]):
        label = f"{agent} | {mode}"
        color = PALETTE.get(mode, "#607D8B")
        ax1.plot(grp["episode"], _rolling(grp["reward"], window),
                 label=label, color=color, linewidth=1.8)
        ax1.fill_between(
            grp["episode"],
            _rolling(grp["reward"] - grp["reward"].rolling(window, min_periods=1).std(), window),
            _rolling(grp["reward"] + grp["reward"].rolling(window, min_periods=1).std(), window),
            alpha=0.15, color=color,
        )
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Return G₀")
    ax1.set_title("Reward vs Episode")
    ax1.legend(fontsize=8)

    # ── Panel 2: Exit Success Rate ────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    for (agent, mode), grp in df.groupby(["agent_type", "reward_mode"]):
        label = f"{agent} | {mode}"
        color = PALETTE.get(mode, "#607D8B")
        success_rate = _rolling(grp["exit_success"].astype(float) * 100, window)
        ax2.plot(grp["episode"], success_rate, label=label, color=color, linewidth=1.8)
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Exit Success Rate (%)")
    ax2.set_title("Success Rate (rolling avg)")
    ax2.set_ylim(-5, 105)
    ax2.legend(fontsize=8)

    # ── Panel 3: Epsilon Decay ────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    for (agent, mode), grp in df.groupby(["agent_type", "reward_mode"]):
        if grp["epsilon"].max() > 0:
            label = f"{agent} | {mode}"
            color = PALETTE.get(agent, "#607D8B")
            ax3.plot(grp["episode"], grp["epsilon"], label=label,
                     color=color, linewidth=1.5, alpha=0.85)
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("ε (Exploration Rate)")
    ax3.set_title("Exploration Decay  ε_t = max(ε_min, ε_0 · dᵗ)")
    ax3.legend(fontsize=8)

    # ── Panel 4: Survival Distribution ───────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    for (agent, mode), grp in df.groupby(["agent_type", "reward_mode"]):
        label = f"{agent} | {mode}"
        color = PALETTE.get(mode, "#607D8B")
        sns.kdeplot(grp["survival_time"], ax=ax4, label=label,
                    color=color, fill=True, alpha=0.25, linewidth=1.5)
    ax4.set_xlabel("Survival Time (fraction of max steps)")
    ax4.set_ylabel("Density")
    ax4.set_title("Survival Time Distribution")
    ax4.legend(fontsize=8)

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.01)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {out_path}")


def plot_goodhart_comparison(
    df: pd.DataFrame,
    out_path: str,
    window: int = 50,
) -> None:
    """
    Side-by-side Goodhart's Law demonstration:
    Shows how naive reward agents achieve high proxy reward but
    FAIL to reach the exit, while shaped reward succeeds.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Goodhart's Law in RL:  When the measure becomes the target...",
        fontsize=13, fontweight="bold"
    )

    modes = ["shaped", "naive_food", "naive_survival"]
    labels = {
        "shaped":         "Shaped Reward\n(Anti-Goodhart)",
        "naive_food":     "Naive: Food Only\n(Proxy = Food Count)",
        "naive_survival": "Naive: Survival Only\n(Proxy = Steps Alive)",
    }

    # Panel 1: Proxy metric (reward)
    ax = axes[0]
    for mode in modes:
        grp = df[df["reward_mode"] == mode]
        if len(grp) == 0:
            continue
        color = PALETTE.get(mode, "#607D8B")
        ax.plot(grp["episode"], _rolling(grp["reward"], window),
                label=labels[mode], color=color, linewidth=2)
    ax.set_title("Proxy Metric\n(Total Reward)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg Reward (rolling)")
    ax.legend(fontsize=7.5)

    # Panel 2: True objective (exit success)
    ax = axes[1]
    for mode in modes:
        grp = df[df["reward_mode"] == mode]
        if len(grp) == 0:
            continue
        color  = PALETTE.get(mode, "#607D8B")
        srate  = _rolling(grp["exit_success"].astype(float) * 100, window)
        ax.plot(grp["episode"], srate, label=labels[mode], color=color, linewidth=2)
    ax.set_title("True Objective\n(Exit Success Rate %)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(-5, 105)
    ax.legend(fontsize=7.5)

    # Panel 3: Lava contacts (risk metric)
    ax = axes[2]
    for mode in modes:
        grp = df[df["reward_mode"] == mode]
        if len(grp) == 0:
            continue
        color = PALETTE.get(mode, "#607D8B")
        ax.plot(grp["episode"], _rolling(grp["lava_contacts"].astype(float), window),
                label=labels[mode], color=color, linewidth=2)
    ax.set_title("Safety Metric\n(Avg Lava Contacts)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Lava Contacts")
    ax.legend(fontsize=7.5)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Goodhart comparison → {out_path}")


def load_all_logs(logs_dir: str) -> pd.DataFrame:
    """Load and concatenate all CSV logs from a directory."""
    dfs = []
    for csv_path in Path(logs_dir).glob("*.csv"):
        try:
            df = pd.read_csv(csv_path)
            dfs.append(df)
        except Exception as e:
            print(f"  [warn] Could not read {csv_path}: {e}")
    if not dfs:
        raise FileNotFoundError(f"No CSV logs found in {logs_dir}")
    return pd.concat(dfs, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot Lava Escape RL training curves")
    parser.add_argument("--logs",    default="../results/logs",   help="Path to logs directory")
    parser.add_argument("--out",     default="../results/plots",  help="Output directory for plots")
    parser.add_argument("--window",  type=int, default=50,        help="Rolling average window")
    parser.add_argument("--compare", action="store_true",         help="Generate Goodhart comparison plot")
    args = parser.parse_args()

    logs_dir = Path(__file__).resolve().parent.parent.parent / "results" / "logs"
    out_dir  = Path(__file__).resolve().parent.parent.parent / "results" / "plots"

    if args.logs != "../results/logs":
        logs_dir = Path(args.logs)
    if args.out != "../results/plots":
        out_dir = Path(args.out)

    print(f"\nLoading logs from: {logs_dir}")
    df = load_all_logs(str(logs_dir))
    print(f"Loaded {len(df)} episode rows from {df['agent_type'].nunique()} agent types.\n")

    plot_learning_curves(
        df,
        out_path=str(out_dir / "learning_curves.png"),
        window=args.window,
    )

    if args.compare:
        plot_goodhart_comparison(
            df,
            out_path=str(out_dir / "goodhart_comparison.png"),
            window=args.window,
        )
