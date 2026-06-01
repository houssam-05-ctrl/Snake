"""
Reward functions for Lava Escape RL.

This module implements two reward designs side-by-side to demonstrate
Goodhart's Law experimentally:

    NaiveReward:   Rewards only food collection OR only survival.
                   An agent trained on this quickly learns to exploit
                   the metric rather than genuinely solving the task.

    ShapedReward:  A multi-objective reward that balances:
                   - Exit incentive  (primary objective)
                   - Food reward     (energy source)
                   - Exploration     (novelty bonus)
                   - Survival        (small per-step)
                   - Lava proximity  (shaping penalty)
                   - Loop avoidance  (anti-stagnation)

Goodhart's Law: "When a measure becomes a target, it ceases to be
                a good measure."  — Charles Goodhart (1975)

The shaped reward is designed so that the optimal policy under it
genuinely solves the task (reaching the exit), not just maximises
the proxy metric.
"""

from __future__ import annotations

import numpy as np
from collections import deque
from typing import Tuple

from env.lava import LavaDynamics, LAVA, EXIT, FOOD


class NaiveReward:
    """
    Naive reward function — demonstrates Goodhart's Law.

    Two variants:
      'food_only':     +R for each food eaten; agent learns to circle food.
      'survival_only': +r per step alive;  agent learns to avoid exit (exit = death).
    """

    def __init__(self, mode: str = "food_only") -> None:
        assert mode in ("food_only", "survival_only"), f"Unknown mode: {mode}"
        self.mode = mode
        self.food_reward    = 5.0
        self.survival_bonus = 0.1

    def compute(
        self,
        *,
        ate_food: bool,
        reached_exit: bool,
        hit_lava: bool,
        hit_wall: bool,
        **kwargs,
    ) -> Tuple[float, bool]:
        """
        Returns (reward, done).

        Note: Under 'food_only', reaching the exit gives NO reward,
        so the agent actively avoids it!
        """
        done = hit_lava or hit_wall
        reward = 0.0

        if hit_lava or hit_wall:
            return -10.0, True

        if self.mode == "food_only":
            reward = self.food_reward if ate_food else 0.0
            # Exit: no reward → agent ignores the actual goal
        elif self.mode == "survival_only":
            reward = self.survival_bonus
            # Exit: terminates episode → agent avoids it!

        return reward, done


class ShapedReward:
    """
    Anti-Goodhart shaped reward function.

    The total reward at each step is:

        R(s,a) = w_exit  · 𝟙[reached exit]   * exit_bonus
               + w_food  · 𝟙[ate food]        * food_reward
               + w_surv  · survival_bonus      (per step)
               + w_expl  · 𝟙[new cell visited] * exploration_bonus
               - w_lava  · proximity_penalty(s)
               - w_loop  · 𝟙[loop detected]   * loop_penalty
               - w_stag  · 𝟙[stagnating]      * stagnation_penalty

    Design principles:
      1. Exit reward dominates — agent's expected return is maximised
         only by reaching the exit.
      2. Food is a secondary signal — helpful but not sufficient alone.
      3. Exploration bonus decays naturally as the agent visits all cells.
      4. Lava proximity creates a smooth gradient avoiding hazards.
      5. Loop/stagnation penalties break reward-farming cycles.
    """

    def __init__(
        self,
        exit_bonus:           float = 100.0,
        food_reward:          float = 5.0,
        survival_per_step:    float = 0.1,
        exploration_bonus:    float = 0.5,
        lava_proximity_pen:   float = 2.0,
        loop_penalty:         float = 1.0,
        stagnation_penalty:   float = 0.5,
        loop_window:          int   = 20,
        stagnation_threshold: int   = 30,
    ) -> None:
        self.exit_bonus           = exit_bonus
        self.food_reward          = food_reward
        self.survival_per_step    = survival_per_step
        self.exploration_bonus    = exploration_bonus
        self.lava_proximity_pen   = lava_proximity_pen
        self.loop_penalty         = loop_penalty
        self.stagnation_penalty   = stagnation_penalty
        self.loop_window          = loop_window
        self.stagnation_threshold = stagnation_threshold

        self._visited:        set  = set()
        self._recent_cells:   deque = deque(maxlen=loop_window)
        self._steps_no_progress: int = 0
        self._last_food_step: int = 0
        self._current_step:   int = 0

    def reset(self) -> None:
        """Reset per-episode state."""
        self._visited.clear()
        self._recent_cells.clear()
        self._steps_no_progress = 0
        self._last_food_step    = 0
        self._current_step      = 0

    def compute(
        self,
        *,
        grid: np.ndarray,
        snake_head: Tuple[int, int],
        lava_engine: LavaDynamics,
        ate_food: bool,
        reached_exit: bool,
        hit_lava: bool,
        hit_wall: bool,
        hit_self: bool,
    ) -> Tuple[float, bool]:
        """
        Compute the shaped reward for one environment step.

        Args:
            grid:         Current grid state.
            snake_head:   (row, col) of snake head.
            lava_engine:  LavaDynamics instance for proximity penalty.
            ate_food:     Whether the snake ate food this step.
            reached_exit: Whether the snake reached the exit.
            hit_lava:     Whether the snake collided with lava.
            hit_wall:     Whether the snake hit a wall / body.
            hit_self:     Whether the snake collided with its own body.

        Returns:
            reward: Float reward signal.
            done:   Whether the episode should terminate.
        """
        self._current_step += 1
        r, c = snake_head

        # ── Terminal events ──────────────────────────────────────────────
        if hit_lava or hit_wall or hit_self:
            return -15.0, True

        if reached_exit:
            # Scale exit reward by exploration: reward complete coverage
            coverage = len(self._visited) / max(1, self._count_empty(grid))
            return self.exit_bonus * (0.5 + 0.5 * coverage), True

        # ── Accumulate per-step rewards ──────────────────────────────────
        reward = 0.0

        # Survival bonus
        reward += self.survival_per_step

        # Food reward
        if ate_food:
            reward += self.food_reward
            self._last_food_step    = self._current_step
            self._steps_no_progress = 0

        # Exploration bonus (first visit to this cell)
        if (r, c) not in self._visited:
            reward += self.exploration_bonus
            self._visited.add((r, c))

        # Lava proximity penalty (smooth gradient)
        prox_penalty = lava_engine.proximity_penalty(grid, r, c, radius=2)
        reward -= self.lava_proximity_pen * prox_penalty

        # Loop detection penalty
        if (r, c) in self._recent_cells:
            reward -= self.loop_penalty
        self._recent_cells.append((r, c))

        # Stagnation penalty
        self._steps_no_progress += 1
        if self._steps_no_progress > self.stagnation_threshold:
            reward -= self.stagnation_penalty

        return reward, False

    @staticmethod
    def _count_empty(grid: np.ndarray) -> int:
        """Count navigable (non-wall) cells."""
        return int(np.sum(grid != 1))
