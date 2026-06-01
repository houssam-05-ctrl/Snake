"""
Experience Replay Buffer for DQN.

Implements a fixed-capacity circular buffer that stores (s, a, r, s', done)
transitions. Uniform random sampling breaks temporal correlations,
a critical requirement for stable neural network training in RL.

Why experience replay matters:
  - Raw trajectories are highly correlated (s_t → s_{t+1} is sequential)
  - Correlated updates cause catastrophic divergence in neural networks
  - Replay buffer samples uniformly from stored transitions → breaks correlation
  - Allows reuse of rare transitions (e.g., exit events) multiple times
"""

from __future__ import annotations

from collections import deque
from typing import Tuple

import numpy as np


class ReplayBuffer:
    """
    Uniform experience replay buffer.

    Stores at most `capacity` transitions. When full, oldest
    transitions are evicted (FIFO via deque).

    Attributes:
        capacity: Maximum number of stored transitions.
        obs_dim:  Dimensionality of observation vectors.
    """

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity = capacity
        self.obs_dim  = obs_dim
        self._buffer: deque = deque(maxlen=capacity)

    def push(
        self,
        obs:      np.ndarray,
        action:   int,
        reward:   float,
        next_obs: np.ndarray,
        done:     bool,
    ) -> None:
        """Store a single transition."""
        self._buffer.append((
            obs.astype(np.float32),
            int(action),
            float(reward),
            next_obs.astype(np.float32),
            float(done),
        ))

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample a random mini-batch of transitions.

        Returns five numpy arrays:
            obs_batch:      (B, obs_dim)  float32
            action_batch:   (B,)          int64
            reward_batch:   (B,)          float32
            next_obs_batch: (B, obs_dim)  float32
            done_batch:     (B,)          float32
        """
        assert len(self) >= batch_size, "Not enough samples in buffer."
        indices = np.random.choice(len(self._buffer), size=batch_size, replace=False)
        batch   = [self._buffer[i] for i in indices]

        obs_b, act_b, rew_b, nobs_b, done_b = zip(*batch)
        return (
            np.array(obs_b,   dtype=np.float32),
            np.array(act_b,   dtype=np.int64),
            np.array(rew_b,   dtype=np.float32),
            np.array(nobs_b,  dtype=np.float32),
            np.array(done_b,  dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def is_ready(self) -> bool:
        """True if enough samples exist to start training."""
        return len(self._buffer) >= 1000
