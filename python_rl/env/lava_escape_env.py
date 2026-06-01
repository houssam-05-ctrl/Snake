"""
LavaEscapeEnv — Custom Gymnasium environment.

A stochastic, partially-observable grid-world where an RL agent
controls a snake navigating a lava maze toward an exit.

MDP Formulation
---------------
State space   S : Flattened grid observations + snake head position
                  |S| = H × W × C  (C channels: cell type, lava age, distance-to-exit)
Action space  A : {UP=0, DOWN=1, LEFT=2, RIGHT=3}  — discrete, |A|=4
Transitions   P(s'|s,a): Stochastic — lava spread changes next state randomly
Reward        R(s,a): ShapedReward (see rewards/__init__.py)
Horizon       T : max_steps (configurable)

Observation Encoding (multi-channel flat vector):
  Channel 0 — cell type   (normalised to [0,1])
  Channel 1 — lava age    (how long a cell has been lava, normalised)
  Channel 2 — dist-to-exit (BFS distance, normalised)
  + 2 scalars: snake_head_row/col (normalised)

Total obs dim = H * W * 3 + 2
"""

from __future__ import annotations

import copy
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from env.maze import (
    generate_maze, place_exit, find_empty_cells,
    EMPTY, WALL, LAVA, FOOD, EXIT, SNAKE,
)
from env.lava import LavaDynamics, COOLED
from rewards import ShapedReward, NaiveReward


# Action constants
UP    = 0
DOWN  = 1
LEFT  = 2
RIGHT = 3

DELTA = {
    UP:    (-1,  0),
    DOWN:  ( 1,  0),
    LEFT:  ( 0, -1),
    RIGHT: ( 0,  1),
}


class LavaEscapeEnv(gym.Env):
    """
    Gymnasium-compatible environment for Lava Escape RL.

    The environment is fully configurable via a YAML config dict.
    Pass `reward_mode='shaped'` (default) for anti-Goodhart reward,
    or `reward_mode='naive_food'` / `reward_mode='naive_survival'`
    to reproduce Goodhart failure cases.

    Example:
        env = LavaEscapeEnv(config, reward_mode='shaped')
        obs, info = env.reset(seed=42)
        obs, reward, terminated, truncated, info = env.step(action)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        config: Dict[str, Any],
        reward_mode: str = "shaped",
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        env_cfg   = config.get("environment", {})
        self.H    = env_cfg.get("grid_height", 20)
        self.W    = env_cfg.get("grid_width",  20)
        self.max_steps = env_cfg.get("max_steps", 500)

        lava_cfg  = env_cfg.get("lava", {})
        self._lava_initial  = lava_cfg.get("initial_count",   10)
        self._spread_prob   = lava_cfg.get("spread_prob",      0.08)
        self._cool_prob     = lava_cfg.get("cool_prob",        0.03)
        self._reignite_prob = lava_cfg.get("reignite_prob",    0.02)
        self._spread_int    = lava_cfg.get("spread_interval",  5)

        obs_cfg   = env_cfg.get("obstacles", {})
        self._obstacle_count = obs_cfg.get("count", 8)

        food_cfg  = env_cfg.get("food", {})
        self._food_count  = food_cfg.get("count",   3)
        self._food_respawn = food_cfg.get("respawn", True)

        rew_cfg   = config.get("rewards", {})
        if reward_mode == "shaped":
            self._reward_fn = ShapedReward(
                exit_bonus=rew_cfg.get("exit_bonus", 100.0),
                food_reward=rew_cfg.get("food_reward", 5.0),
                survival_per_step=rew_cfg.get("survival_per_step", 0.1),
                exploration_bonus=rew_cfg.get("exploration_bonus", 0.5),
                lava_proximity_pen=abs(rew_cfg.get("lava_proximity_penalty", -2.0)),
                loop_penalty=abs(rew_cfg.get("loop_penalty", -1.0)),
                stagnation_penalty=abs(rew_cfg.get("stagnation_penalty", -0.5)),
            )
        elif reward_mode == "naive_food":
            self._reward_fn = NaiveReward(mode="food_only")
        elif reward_mode == "naive_survival":
            self._reward_fn = NaiveReward(mode="survival_only")
        else:
            raise ValueError(f"Unknown reward_mode: {reward_mode}")

        self.reward_mode = reward_mode
        self.render_mode = render_mode

        # Observation: H*W*3 grid channels + 2 scalars
        obs_dim = self.H * self.W * 3 + 2
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

        # Internal state (initialised in reset())
        self._grid:       np.ndarray = np.zeros((self.H, self.W), dtype=np.int32)
        self._lava_age:   np.ndarray = np.zeros((self.H, self.W), dtype=np.float32)
        self._dist_exit:  np.ndarray = np.zeros((self.H, self.W), dtype=np.float32)
        self._lava_engine: LavaDynamics | None = None
        self._snake_head:  Tuple[int, int] = (0, 0)
        self._snake_body:  deque = deque()
        self._food_tiles:  List[Tuple[int, int]] = []
        self._exit_pos:    Tuple[int, int] = (0, 0)
        self._step_count:  int = 0
        self._rng: np.random.Generator = np.random.default_rng()

        # Episode statistics
        self._ep_food:     int   = 0
        self._ep_lava_contacts: int = 0

        # Renderer
        self._renderer = None

    # ──────────────────────────────────────────────────────────────────────
    # Gymnasium API
    # ──────────────────────────────────────────────────────────────────────

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed)

        # Build maze grid
        self._grid = generate_maze(
            self.W, self.H,
            seed=seed,
            obstacle_count=self._obstacle_count,
        )

        # Place exit
        self._exit_pos = place_exit(self._grid, self._rng)

        # Initialise lava engine and seed lava tiles
        self._lava_engine = LavaDynamics(
            spread_prob=self._spread_prob,
            cool_prob=self._cool_prob,
            reignite_prob=self._reignite_prob,
            spread_interval=self._spread_int,
            seed=int(self._rng.integers(0, 2**31)),
        )
        self._lava_engine.seed_lava(self._grid, self._lava_initial, self._rng)
        self._lava_age = np.zeros((self.H, self.W), dtype=np.float32)

        # Place snake on random empty cell
        empty = find_empty_cells(self._grid)
        assert len(empty) > 0, "No empty cells for snake placement!"
        idx = int(self._rng.integers(len(empty)))
        self._snake_head = empty[idx]
        self._snake_body = deque([self._snake_head])
        self._grid[self._snake_head] = SNAKE

        # Place food
        self._food_tiles = []
        self._place_food(count=self._food_count)

        # Compute BFS distances to exit
        self._dist_exit = self._bfs_distance(self._exit_pos)

        # Reset reward function
        if isinstance(self._reward_fn, ShapedReward):
            self._reward_fn.reset()
        self._lava_engine.reset_counter()

        self._step_count       = 0
        self._ep_food          = 0
        self._ep_lava_contacts = 0

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        assert self.action_space.contains(action), f"Invalid action: {action}"

        self._step_count += 1
        dr, dc = DELTA[action]
        hr, hc = self._snake_head
        nr, nc = hr + dr, hc + dc

        # Boundary check
        nr = max(0, min(self.H - 1, nr))
        nc = max(0, min(self.W - 1, nc))

        cell = self._grid[nr, nc]

        hit_wall  = (cell == WALL)
        hit_lava  = (cell in (LAVA, COOLED))
        hit_self  = ((nr, nc) in self._snake_body and (nr, nc) != self._snake_body[0])
        ate_food  = (cell == FOOD)
        reached_exit = (cell == EXIT)

        if hit_lava:
            self._ep_lava_contacts += 1

        # Move snake (unless hitting wall — stay put but penalise)
        if not hit_wall:
            prev_tail = self._snake_body[-1]
            if not ate_food:
                # Remove tail
                tail = self._snake_body.pop()
                if tail != self._snake_head:
                    self._grid[tail] = EMPTY
            # Add new head
            self._snake_body.appendleft((nr, nc))
            self._snake_head = (nr, nc)
            if not hit_lava and not reached_exit:
                self._grid[nr, nc] = SNAKE

        # Remove eaten food and respawn
        if ate_food:
            self._food_tiles = [(r, c) for (r, c) in self._food_tiles if (r, c) != (nr, nc)]
            self._ep_food += 1
            if self._food_respawn:
                self._place_food(count=1)

        # Update lava dynamics
        self._grid, _ = self._lava_engine.step(self._grid)
        self._update_lava_age()

        # Recompute BFS distances periodically
        if self._step_count % 20 == 0:
            self._dist_exit = self._bfs_distance(self._exit_pos)

        # Compute reward
        rew_kwargs = dict(
            ate_food=ate_food,
            reached_exit=reached_exit,
            hit_lava=hit_lava,
            hit_wall=hit_wall,
            hit_self=hit_self,
        )
        if isinstance(self._reward_fn, ShapedReward):
            rew_kwargs.update(
                grid=self._grid,
                snake_head=self._snake_head,
                lava_engine=self._lava_engine,
            )
        reward, terminated = self._reward_fn.compute(**rew_kwargs)

        truncated = (self._step_count >= self.max_steps)

        obs  = self._get_obs()
        info = self._get_info()
        info.update({
            "ate_food":     ate_food,
            "reached_exit": reached_exit,
            "hit_lava":     hit_lava,
        })

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self) -> Optional[np.ndarray]:
        if self._renderer is None:
            from env.renderer import GridRenderer
            self._renderer = GridRenderer(self.H, self.W)
        return self._renderer.render(self._grid, self._snake_head, self._exit_pos)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ──────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────

    def _place_food(self, count: int) -> None:
        """Place `count` food tiles on random empty cells."""
        empty = find_empty_cells(self._grid)
        count = min(count, len(empty))
        if count == 0:
            return
        indices = self._rng.choice(len(empty), size=count, replace=False)
        for idx in indices:
            r, c = empty[int(idx)]
            self._grid[r, c] = FOOD
            self._food_tiles.append((r, c))

    def _bfs_distance(self, target: Tuple[int, int]) -> np.ndarray:
        """
        BFS from `target` to compute Manhattan-like grid distances.

        Walls and lava block traversal. Used as an oracle distance
        channel in the observation to help the agent orient itself.
        """
        dist = np.full((self.H, self.W), fill_value=self.H * self.W, dtype=np.float32)
        tr, tc = target
        if 0 <= tr < self.H and 0 <= tc < self.W:
            dist[tr, tc] = 0.0
            queue = deque([(tr, tc)])
            while queue:
                r, c = queue.popleft()
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.H and 0 <= nc < self.W:
                        if self._grid[nr, nc] not in (WALL, LAVA, COOLED):
                            if dist[nr, nc] > dist[r, c] + 1:
                                dist[nr, nc] = dist[r, c] + 1
                                queue.append((nr, nc))
        # Normalise
        max_d = max(1.0, float(dist[dist < self.H * self.W].max())) if np.any(dist < self.H * self.W) else 1.0
        dist_norm = np.clip(dist / max_d, 0.0, 1.0)
        return dist_norm

    def _update_lava_age(self) -> None:
        """Track how long each cell has been lava (normalised 0→1)."""
        lava_mask = (self._grid == LAVA)
        self._lava_age[lava_mask]  += 1.0 / self.max_steps
        self._lava_age[~lava_mask]  = 0.0
        self._lava_age = np.clip(self._lava_age, 0.0, 1.0)

    def _get_obs(self) -> np.ndarray:
        """
        Build the flat observation vector.

        Channels (all in [0, 1]):
          0: cell type / 6.0
          1: lava age
          2: BFS distance to exit (inverted: closer = higher)
        + 2 scalars: head_row/H, head_col/W
        """
        ch0 = self._grid.astype(np.float32) / 6.0
        ch1 = self._lava_age
        ch2 = 1.0 - self._dist_exit   # inverted: closer to exit → higher value

        flat = np.concatenate([
            ch0.flatten(), ch1.flatten(), ch2.flatten(),
            [self._snake_head[0] / self.H, self._snake_head[1] / self.W],
        ], dtype=np.float32)
        return flat

    def _get_info(self) -> Dict[str, Any]:
        return {
            "step":          self._step_count,
            "food_eaten":    self._ep_food,
            "lava_contacts": self._ep_lava_contacts,
            "snake_pos":     self._snake_head,
            "exit_pos":      self._exit_pos,
        }
