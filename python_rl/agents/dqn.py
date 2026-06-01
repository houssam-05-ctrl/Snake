"""
Deep Q-Network (DQN) Agent for Lava Escape RL.

Implements DQN with the following enhancements:
  1. Experience Replay      — breaks temporal correlation (ReplayBuffer)
  2. Target Network         — stabilises Q-value targets
  3. Gradient Clipping      — prevents exploding gradients
  4. Decaying ε-greedy      — smooth exploration → exploitation transition

Architecture:
    Input:  obs_dim  (H*W*3 + 2 flattened observation)
    Hidden: [256, 256]  fully-connected ReLU layers
    Output: n_actions   (raw Q-values, one per action)

Loss function:
    L(θ) = E[(r + γ · max_{a'} Q(s',a';θ⁻) - Q(s,a;θ))²]
    where θ⁻ are the parameters of the frozen target network.

Target network update:
    Every `target_update_freq` steps: θ⁻ ← θ  (hard copy)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from agents.replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """
    Fully-connected Q-value network.

    Maps observations → Q(s, a) for all actions simultaneously.
    """

    def __init__(
        self,
        obs_dim:       int,
        n_actions:     int,
        hidden_layers: List[int] = (256, 256),
    ) -> None:
        super().__init__()
        layers = []
        in_dim  = obs_dim
        for h in hidden_layers:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim  = h
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.net(x)


class DQNAgent:
    """
    DQN Agent with experience replay and target network.

    Args:
        obs_dim:            Dimensionality of observation space.
        n_actions:          Number of discrete actions.
        learning_rate:      Adam optimiser learning rate.
        gamma:              Discount factor γ.
        epsilon_start:      Initial exploration rate.
        epsilon_end:        Minimum exploration rate.
        epsilon_decay:      Multiplicative decay per step.
        batch_size:         Mini-batch size for gradient updates.
        replay_buffer_size: Maximum replay buffer capacity.
        target_update_freq: Steps between target network updates.
        hidden_layers:      List of hidden layer widths.
        device:             'cpu', 'cuda', or 'mps'.
    """

    def __init__(
        self,
        obs_dim:            int,
        n_actions:          int   = 4,
        learning_rate:      float = 5e-4,
        gamma:              float = 0.99,
        epsilon_start:      float = 1.0,
        epsilon_end:        float = 0.05,
        epsilon_decay:      float = 0.9995,
        batch_size:         int   = 64,
        replay_buffer_size: int   = 50_000,
        target_update_freq: int   = 100,
        hidden_layers:      List[int] = (256, 256),
        device:             str   = "cpu",
    ) -> None:
        assert TORCH_AVAILABLE, "PyTorch is required for DQNAgent. Install it with: pip install torch"

        self.obs_dim            = obs_dim
        self.n_actions          = n_actions
        self.gamma              = gamma
        self.epsilon            = epsilon_start
        self.epsilon_end        = epsilon_end
        self.epsilon_decay      = epsilon_decay
        self.batch_size         = batch_size
        self.target_update_freq = target_update_freq
        self.device             = torch.device(device)

        # Online and target networks
        self.online = QNetwork(obs_dim, n_actions, list(hidden_layers)).to(self.device)
        self.target = QNetwork(obs_dim, n_actions, list(hidden_layers)).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimiser = optim.Adam(self.online.parameters(), lr=learning_rate)
        self.loss_fn   = nn.MSELoss()
        self.buffer    = ReplayBuffer(replay_buffer_size, obs_dim)

        # Counters
        self._total_steps:    int = 0
        self._total_episodes: int = 0
        self._losses: List[float] = []

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def select_action(self, obs: np.ndarray, greedy: bool = False) -> int:
        """ε-greedy action selection."""
        if not greedy and np.random.random() < self.epsilon:
            return int(np.random.randint(self.n_actions))
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.online(obs_t)
        return int(q_vals.argmax(dim=1).item())

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Push transition to replay buffer."""
        self.buffer.push(obs, action, reward, next_obs, done)
        self._total_steps += 1

    def train_step(self) -> Optional[float]:
        """
        Sample a mini-batch and perform one gradient update.

        Returns loss value, or None if buffer isn't ready yet.

        Update rule (Bellman target):
            y_i = r_i + γ · max_{a'} Q(s'_i, a'; θ⁻) · (1 - done_i)
            L   = MSE(Q(s_i, a_i; θ), y_i)
        """
        if not self.buffer.is_ready:
            return None

        obs_b, act_b, rew_b, nobs_b, done_b = self.buffer.sample(self.batch_size)

        obs_t  = torch.tensor(obs_b,  device=self.device)
        act_t  = torch.tensor(act_b,  device=self.device)
        rew_t  = torch.tensor(rew_b,  device=self.device)
        nobs_t = torch.tensor(nobs_b, device=self.device)
        done_t = torch.tensor(done_b, device=self.device)

        # Current Q-values: Q(s, a; θ)
        q_current = self.online(obs_t).gather(1, act_t.unsqueeze(1)).squeeze(1)

        # Target Q-values: r + γ · max Q(s', ·; θ⁻)
        with torch.no_grad():
            q_next   = self.target(nobs_t).max(dim=1).values
            q_target = rew_t + self.gamma * q_next * (1.0 - done_t)

        loss = self.loss_fn(q_current, q_target)

        self.optimiser.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimiser.step()

        loss_val = float(loss.item())
        self._losses.append(loss_val)

        # Periodic target network update (hard copy)
        if self._total_steps % self.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

        return loss_val

    def decay_epsilon(self) -> float:
        """Decay ε per step (not per episode, unlike Q-learning)."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self._total_episodes += 1
        return self.epsilon

    def save(self, path: str) -> None:
        """Save model weights and metadata."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "online_state_dict":  self.online.state_dict(),
            "target_state_dict":  self.target.state_dict(),
            "optimiser_state":    self.optimiser.state_dict(),
            "epsilon":            self.epsilon,
            "total_steps":        self._total_steps,
            "total_episodes":     self._total_episodes,
        }, path)

    def load(self, path: str) -> None:
        """Restore model weights and metadata."""
        ckpt = torch.load(path, map_location=self.device)
        self.online.load_state_dict(ckpt["online_state_dict"])
        self.target.load_state_dict(ckpt["target_state_dict"])
        self.optimiser.load_state_dict(ckpt["optimiser_state"])
        self.epsilon       = ckpt["epsilon"]
        self._total_steps  = ckpt["total_steps"]
        self._total_episodes = ckpt["total_episodes"]

    @property
    def mean_loss(self) -> float:
        """Moving average loss over last 100 updates."""
        if not self._losses:
            return 0.0
        return float(np.mean(self._losses[-100:]))
