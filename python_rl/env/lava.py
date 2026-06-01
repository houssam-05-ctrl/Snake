"""
Stochastic Lava Dynamics for Lava Escape RL.

Models lava as a probabilistic cellular automaton with three states:

    EMPTY  (0) → can become LAVA if a neighbour is LAVA
    LAVA   (2) → can cool to COOLED
    COOLED (6) → can reignite to LAVA

Transition probabilities are governed by a Markov model:

    P(empty  → lava   | k lava neighbours) = 1 − (1 − p_spread)^k
    P(lava   → cooled)                      = p_cool
    P(cooled → lava)                        = p_reignite
    P(cooled → empty)                       = 1 − p_reignite   (fully cooled)

This stochasticity ensures the environment is non-Markovian from
the agent's local perspective, forcing it to maintain uncertainty
estimates about future hazards — a key challenge for RL agents.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

# Cell type constants (must match maze.py)
EMPTY   = 0
WALL    = 1
LAVA    = 2
FOOD    = 3
EXIT    = 4
SNAKE   = 5
COOLED  = 6   # Recently cooled lava (can reignite)


class LavaDynamics:
    """
    Stochastic lava spread / cool engine.

    The lava update is applied every `spread_interval` environment steps,
    keeping the per-step computational cost low while maintaining dynamic
    hazards across an episode.

    Attributes:
        spread_prob:    P(empty cell → lava | at least one lava neighbour).
        cool_prob:      P(lava cell → cooled).
        reignite_prob:  P(cooled cell → lava again).
        spread_interval: How many env steps between lava updates.
    """

    def __init__(
        self,
        spread_prob: float = 0.08,
        cool_prob: float = 0.03,
        reignite_prob: float = 0.02,
        spread_interval: int = 5,
        seed: int | None = None,
    ) -> None:
        self.spread_prob     = spread_prob
        self.cool_prob       = cool_prob
        self.reignite_prob   = reignite_prob
        self.spread_interval = spread_interval
        self._rng            = np.random.default_rng(seed)
        self._step_counter   = 0

    def seed_lava(
        self,
        grid: np.ndarray,
        count: int,
        rng: np.random.Generator,
    ) -> None:
        """
        Randomly place `count` initial lava tiles on EMPTY cells.

        Lava is never placed on WALL, EXIT, FOOD, or SNAKE tiles.
        """
        h, w = grid.shape
        candidates = [
            (r, c)
            for r in range(1, h - 1)
            for c in range(1, w - 1)
            if grid[r, c] == EMPTY
        ]
        count = min(count, len(candidates))
        indices = rng.choice(len(candidates), size=count, replace=False)
        for idx in indices:
            r, c = candidates[int(idx)]
            grid[r, c] = LAVA

    def step(self, grid: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Advance lava dynamics by one environment step.

        The actual update only fires every `spread_interval` steps;
        between updates the grid is returned unchanged. This simulates
        slower geological timescales vs. the agent's fast movement.

        Args:
            grid: Current grid state (modified in-place).

        Returns:
            grid:        Updated grid.
            new_lava:    Number of newly created lava tiles this step.
        """
        self._step_counter += 1
        if self._step_counter % self.spread_interval != 0:
            return grid, 0

        new_lava = 0
        h, w = grid.shape
        new_grid = grid.copy()

        for r in range(1, h - 1):
            for c in range(1, w - 1):
                cell = grid[r, c]

                # --- LAVA → COOLED ---
                if cell == LAVA:
                    if self._rng.random() < self.cool_prob:
                        new_grid[r, c] = COOLED

                # --- COOLED → LAVA or EMPTY ---
                elif cell == COOLED:
                    if self._rng.random() < self.reignite_prob:
                        new_grid[r, c] = LAVA
                        new_lava += 1
                    else:
                        new_grid[r, c] = EMPTY

                # --- EMPTY → LAVA (spread from neighbours) ---
                elif cell == EMPTY:
                    lava_neighbours = self._count_lava_neighbours(grid, r, c)
                    if lava_neighbours > 0:
                        # P(spread) = 1 - (1 - p)^k  [independent neighbour model]
                        p_spread = 1.0 - (1.0 - self.spread_prob) ** lava_neighbours
                        if self._rng.random() < p_spread:
                            new_grid[r, c] = LAVA
                            new_lava += 1

        # Preserve protected cells — never overwrite these
        protected_mask = np.isin(grid, [WALL, FOOD, EXIT, SNAKE])
        new_grid[protected_mask] = grid[protected_mask]

        grid[:] = new_grid
        return grid, new_lava

    def _count_lava_neighbours(self, grid: np.ndarray, r: int, c: int) -> int:
        """Count the number of LAVA cells in the 4-connected neighbourhood."""
        count = 0
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            if grid[r + dr, c + dc] == LAVA:
                count += 1
        return count

    def proximity_penalty(
        self,
        grid: np.ndarray,
        snake_r: int,
        snake_c: int,
        radius: int = 2,
    ) -> float:
        """
        Compute a distance-weighted proximity penalty for being near lava.

        Penalty = Σ  1 / (manhattan_distance + 1)   for each lava cell within `radius`.

        This creates a smooth gradient signal encouraging the agent to
        maintain safe clearance from lava tiles even without direct contact.

        Args:
            grid:    Current grid.
            snake_r: Snake head row.
            snake_c: Snake head col.
            radius:  Search radius in Manhattan distance.

        Returns:
            penalty: Float ≥ 0 (to be negated by reward function).
        """
        h, w = grid.shape
        penalty = 0.0
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                nr, nc = snake_r + dr, snake_c + dc
                if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == LAVA:
                    dist = abs(dr) + abs(dc)
                    penalty += 1.0 / (dist + 1)
        return penalty

    def reset_counter(self) -> None:
        """Reset the internal step counter (call at episode start)."""
        self._step_counter = 0
