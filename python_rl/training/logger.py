"""
Episode Logger — CSV-based training data recorder.

Records per-episode statistics to a CSV file for post-hoc analysis,
experiment tracking, and reproduction of results.

CSV Schema:
    episode        : int    — episode index (1-based)
    reward         : float  — total undiscounted return G_0 = Σ r_t
    steps          : int    — number of steps until termination
    survival_time  : float  — steps as fraction of max_steps
    lava_contacts  : int    — times snake touched lava
    food_collected : int    — food tiles eaten
    exit_success   : bool   — 1 if agent reached exit, 0 otherwise
    epsilon        : float  — exploration rate at episode end
    q_table_size   : int    — (Q-learning only) number of Q-table entries
    mean_loss      : float  — (DQN only) mean Bellman loss last 100 steps
    agent_type     : str    — 'q_learning' | 'dqn'
    reward_mode    : str    — 'shaped' | 'naive_food' | 'naive_survival'
"""

from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


FIELDNAMES = [
    "episode",
    "reward",
    "steps",
    "survival_time",
    "lava_contacts",
    "food_collected",
    "exit_success",
    "epsilon",
    "q_table_size",
    "mean_loss",
    "agent_type",
    "reward_mode",
]


class EpisodeLogger:
    """
    Streams episode statistics to a CSV file.

    Creates the file with a header row on first write.
    Appends rows without re-writing the header on subsequent runs
    (useful for resuming interrupted training).

    Usage:
        logger = EpisodeLogger("results/logs/q_shaped.csv", agent_type="q_learning")
        logger.log(episode=1, reward=42.3, steps=150, ...)
        logger.close()
    """

    def __init__(
        self,
        filepath:    str,
        agent_type:  str = "q_learning",
        reward_mode: str = "shaped",
        overwrite:   bool = True,
    ) -> None:
        self.filepath    = Path(filepath)
        self.agent_type  = agent_type
        self.reward_mode = reward_mode

        self.filepath.parent.mkdir(parents=True, exist_ok=True)

        mode = "w" if overwrite else "a"
        write_header = overwrite or not self.filepath.exists()

        self._file   = open(self.filepath, mode, newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDNAMES)

        if write_header:
            self._writer.writeheader()

        self._episode_count = 0
        self._best_reward   = float("-inf")

    def log(
        self,
        *,
        episode:        int,
        reward:         float,
        steps:          int,
        max_steps:      int   = 500,
        lava_contacts:  int   = 0,
        food_collected: int   = 0,
        exit_success:   bool  = False,
        epsilon:        float = 0.0,
        q_table_size:   int   = 0,
        mean_loss:      float = 0.0,
    ) -> None:
        """Write one episode row to the CSV."""
        row: Dict[str, Any] = {
            "episode":        episode,
            "reward":         round(reward, 4),
            "steps":          steps,
            "survival_time":  round(steps / max(1, max_steps), 4),
            "lava_contacts":  lava_contacts,
            "food_collected": food_collected,
            "exit_success":   int(exit_success),
            "epsilon":        round(epsilon, 5),
            "q_table_size":   q_table_size,
            "mean_loss":      round(mean_loss, 6),
            "agent_type":     self.agent_type,
            "reward_mode":    self.reward_mode,
        }
        self._writer.writerow(row)
        self._file.flush()

        self._episode_count += 1
        if reward > self._best_reward:
            self._best_reward = reward

    def close(self) -> None:
        """Flush and close the CSV file."""
        self._file.flush()
        self._file.close()

    @property
    def best_reward(self) -> float:
        return self._best_reward

    @property
    def episodes_logged(self) -> int:
        return self._episode_count

    def __enter__(self) -> "EpisodeLogger":
        return self

    def __exit__(self, *args) -> None:
        self.close()
