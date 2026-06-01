"""
Tabular Q-Learning Agent for Lava Escape RL.

Implements the classic Q-learning update rule:

    Q(s, a) ← Q(s, a) + α · [r + γ · max_{a'} Q(s', a') - Q(s, a)]

Where:
    α  (alpha)   : learning rate  — how much we update from new info
    γ  (gamma)   : discount factor — how much we value future rewards
    ε  (epsilon) : exploration rate — probability of random action

Exploration Strategies:
    1. ε-greedy:         act randomly with prob ε, greedy otherwise
    2. Decaying ε-greedy: ε_t = max(ε_min, ε_start · decay^t)
    3. Softmax:          P(a|s) ∝ exp(Q(s,a) / τ)   [temperature τ]

Since the observation space is continuous (float32 vector), we
discretise it via a hash of the snake position + local neighbourhood,
making tabular Q-learning tractable.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


class QLearningAgent:
    """
    Tabular Q-Learning with configurable exploration strategy.

    The state is discretised as (snake_head_row, snake_head_col,
    local_4x4_neighbourhood_hash) to keep the table small while
    retaining local context about lava/food/walls.

    Attributes:
        alpha:          Learning rate α ∈ (0, 1].
        gamma:          Discount factor γ ∈ [0, 1].
        epsilon:        Current exploration rate ε.
        epsilon_min:    Floor for ε decay.
        epsilon_decay:  Multiplicative decay per episode.
        n_actions:      Size of action space (4).
        strategy:       'epsilon_greedy' | 'softmax'.
        temperature:    Softmax temperature τ (used if strategy='softmax').
    """

    def __init__(
        self,
        alpha:          float = 0.1,
        gamma:          float = 0.99,
        epsilon_start:  float = 1.0,
        epsilon_end:    float = 0.05,
        epsilon_decay:  float = 0.995,
        n_actions:      int   = 4,
        strategy:       str   = "epsilon_greedy",
        temperature:    float = 1.0,
    ) -> None:
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon_start
        self.epsilon_min   = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.n_actions     = n_actions
        self.strategy      = strategy
        self.temperature   = temperature

        # Q-table: state_key → [Q(s,0), Q(s,1), Q(s,2), Q(s,3)]
        self._Q: Dict[Tuple, np.ndarray] = {}

        # Statistics
        self.total_updates: int   = 0
        self.total_episodes: int  = 0

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def select_action(self, obs: np.ndarray, greedy: bool = False) -> int:
        """
        Select an action given the current observation.

        Args:
            obs:    Flat observation vector from the environment.
            greedy: If True, always exploit (used for evaluation).

        Returns:
            action: Integer in {0,1,2,3}.
        """
        state_key = self._obs_to_key(obs)
        q_vals    = self._get_q(state_key)

        if greedy:
            return int(np.argmax(q_vals))

        if self.strategy == "softmax":
            return self._softmax_action(q_vals)
        else:
            # ε-greedy (default)
            if np.random.random() < self.epsilon:
                return int(np.random.randint(self.n_actions))
            return int(np.argmax(q_vals))

    def update(
        self,
        obs:      np.ndarray,
        action:   int,
        reward:   float,
        next_obs: np.ndarray,
        done:     bool,
    ) -> float:
        """
        Apply the Q-learning update rule:

            Q(s,a) ← Q(s,a) + α·[r + γ·max_a' Q(s',a')·(1-done) - Q(s,a)]

        Args:
            obs:      Observation before action.
            action:   Action taken.
            reward:   Reward received.
            next_obs: Observation after action.
            done:     Whether episode terminated.

        Returns:
            td_error: The temporal difference error |target - Q(s,a)|.
        """
        sk       = self._obs_to_key(obs)
        nk       = self._obs_to_key(next_obs)
        q_vals   = self._get_q(sk)
        q_next   = self._get_q(nk)

        target   = reward + self.gamma * np.max(q_next) * (1.0 - float(done))
        td_error = target - q_vals[action]

        q_vals[action] += self.alpha * td_error
        self._Q[sk]     = q_vals

        self.total_updates += 1
        return abs(float(td_error))

    def decay_epsilon(self) -> float:
        """Decay ε after each episode. Returns updated ε."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.total_episodes += 1
        return self.epsilon

    def get_q_table_size(self) -> int:
        """Return number of unique states in the Q-table."""
        return len(self._Q)

    def save(self, path: str) -> None:
        """Persist Q-table and parameters to disk."""
        payload = {
            "Q":             self._Q,
            "alpha":         self.alpha,
            "gamma":         self.gamma,
            "epsilon":       self.epsilon,
            "epsilon_min":   self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "strategy":      self.strategy,
            "temperature":   self.temperature,
            "total_updates": self.total_updates,
            "total_episodes": self.total_episodes,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path: str) -> None:
        """Restore Q-table and parameters from disk."""
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self._Q            = payload["Q"]
        self.alpha         = payload["alpha"]
        self.gamma         = payload["gamma"]
        self.epsilon       = payload["epsilon"]
        self.epsilon_min   = payload["epsilon_min"]
        self.epsilon_decay = payload["epsilon_decay"]
        self.strategy      = payload["strategy"]
        self.temperature   = payload["temperature"]
        self.total_updates = payload["total_updates"]
        self.total_episodes = payload["total_episodes"]

    # ──────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────

    def _obs_to_key(self, obs: np.ndarray) -> Tuple:
        """
        Discretise the continuous observation into a hashable state key.

        Strategy:
          - Extract snake head position (last 2 elements of obs, scaled)
          - Extract local 3×3 cell-type channel around head
          - Hash into a tuple for dict lookup

        This drastically reduces the state space while preserving
        the locally relevant information for Q-table lookups.
        """
        # Last 2 values: normalised head row/col
        head_r_norm = obs[-2]
        head_c_norm = obs[-1]
        # Discretise to integers (0..H-1, 0..W-1 approx)
        hr = int(round(head_r_norm * 19))
        hc = int(round(head_c_norm * 19))

        # Cell-type channel: first H*W values of obs, reshape to (H,W)
        n = 20 * 20
        cell_channel = obs[:n].reshape(20, 20)
        # Grab 3x3 neighbourhood around head
        r0, r1 = max(0, hr-1), min(19, hr+2)
        c0, c1 = max(0, hc-1), min(19, hc+2)
        local   = cell_channel[r0:r1, c0:c1]
        # Quantise to 4 levels to reduce key space
        local_q = (local * 24).astype(np.int8)

        return (hr, hc) + tuple(local_q.flatten())

    def _get_q(self, state_key: Tuple) -> np.ndarray:
        """Return Q-values for a state, initialising optimistically to 0."""
        if state_key not in self._Q:
            self._Q[state_key] = np.zeros(self.n_actions, dtype=np.float64)
        return self._Q[state_key]

    def _softmax_action(self, q_vals: np.ndarray) -> int:
        """
        Select action using Boltzmann (softmax) exploration:

            P(a) = exp(Q(s,a) / τ) / Σ_{a'} exp(Q(s,a') / τ)

        Higher τ → more uniform exploration.
        Lower τ  → more greedy exploitation.
        """
        scaled  = q_vals / max(self.temperature, 1e-8)
        shifted = scaled - np.max(scaled)  # numerical stability
        probs   = np.exp(shifted)
        probs  /= probs.sum()
        return int(np.random.choice(self.n_actions, p=probs))
