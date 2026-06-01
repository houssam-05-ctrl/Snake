"""
DQN Training Loop for Lava Escape RL.

Usage:
    python training/train_dqn.py                       # shaped reward
    python training/train_dqn.py --reward naive_food   # Goodhart demo
    python training/train_dqn.py --episodes 2000 --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env.lava_escape_env import LavaEscapeEnv
from agents.dqn import DQNAgent
from training.logger import EpisodeLogger


def load_config(path: str = "config.yaml") -> dict:
    config_path = Path(__file__).resolve().parent.parent / path
    with open(config_path) as f:
        return yaml.safe_load(f)


def train(
    reward_mode: str = "shaped",
    episodes:    int | None = None,
    device:      str = "cpu",
    seed:        int = 42,
) -> None:
    """
    DQN training loop.

    For each step:
        1. Select action (ε-greedy via online network)
        2. Execute in environment → (s', r, done)
        3. Store (s, a, r, s', done) in replay buffer
        4. Sample mini-batch and compute Bellman targets
        5. Minimise MSE loss: L = (Q(s,a;θ) - y)²
           where y = r + γ · max Q(s',·; θ⁻)
        6. Every `target_update_freq` steps: θ⁻ ← θ
        7. Decay ε
    """
    cfg      = load_config()
    dqn_cfg  = cfg.get("dqn", {})
    log_cfg  = cfg.get("logging", {})
    env_cfg  = cfg.get("environment", {})

    n_episodes = episodes or dqn_cfg.get("episodes", 3000)
    log_every  = log_cfg.get("log_every", 50)
    save_every = log_cfg.get("save_model_every", 500)
    max_steps  = env_cfg.get("max_steps", 500)
    results_dir = Path(__file__).resolve().parent.parent.parent / "results"

    # ── Environment ──────────────────────────────────────────────────────
    env = LavaEscapeEnv(cfg, reward_mode=reward_mode)
    obs, _ = env.reset(seed=seed)
    obs_dim = obs.shape[0]

    # ── Agent ────────────────────────────────────────────────────────────
    agent = DQNAgent(
        obs_dim             = obs_dim,
        n_actions           = 4,
        learning_rate       = dqn_cfg.get("learning_rate",      5e-4),
        gamma               = dqn_cfg.get("gamma",              0.99),
        epsilon_start       = dqn_cfg.get("epsilon_start",      1.0),
        epsilon_end         = dqn_cfg.get("epsilon_end",        0.05),
        epsilon_decay       = dqn_cfg.get("epsilon_decay",      0.9995),
        batch_size          = dqn_cfg.get("batch_size",         64),
        replay_buffer_size  = dqn_cfg.get("replay_buffer_size", 50_000),
        target_update_freq  = dqn_cfg.get("target_update_freq", 100),
        hidden_layers       = dqn_cfg.get("hidden_layers",      [256, 256]),
        device              = device,
    )

    # ── Logger ───────────────────────────────────────────────────────────
    log_name = f"dqn_{reward_mode}.csv"
    logger   = EpisodeLogger(
        filepath    = str(results_dir / "logs" / log_name),
        agent_type  = "dqn",
        reward_mode = reward_mode,
    )

    print(f"\n{'='*60}")
    print(f"  DQN Training — {reward_mode} reward | device={device}")
    print(f"  Episodes : {n_episodes}  |  obs_dim : {obs_dim}")
    print(f"  Seed     : {seed}")
    print(f"{'='*60}\n")

    recent_rewards: list = []
    t_start = time.time()

    for ep in tqdm(range(1, n_episodes + 1), desc="Training", ncols=80):
        obs, _ = env.reset(seed=seed + ep)
        ep_reward    = 0.0
        ep_steps     = 0
        exit_success = False

        done = truncated = False
        while not (done or truncated):
            action = agent.select_action(obs)
            next_obs, reward, done, truncated, info = env.step(action)

            agent.store_transition(obs, action, reward, next_obs, done or truncated)
            agent.train_step()

            obs        = next_obs
            ep_reward += reward
            ep_steps  += 1

            if info.get("reached_exit", False):
                exit_success = True

        agent.decay_epsilon()

        logger.log(
            episode        = ep,
            reward         = ep_reward,
            steps          = ep_steps,
            max_steps      = max_steps,
            lava_contacts  = info.get("lava_contacts", 0),
            food_collected = info.get("food_eaten",    0),
            exit_success   = exit_success,
            epsilon        = agent.epsilon,
            mean_loss      = agent.mean_loss,
        )

        recent_rewards.append(ep_reward)
        if len(recent_rewards) > 100:
            recent_rewards.pop(0)

        if ep % log_every == 0:
            avg_r   = np.mean(recent_rewards)
            elapsed = time.time() - t_start
            print(
                f"  ep {ep:5d} | avg_reward={avg_r:8.2f} | "
                f"ε={agent.epsilon:.3f} | loss={agent.mean_loss:.4f} | "
                f"buf={len(agent.buffer)} | t={elapsed:.0f}s"
            )

        if ep % save_every == 0:
            ckpt = str(results_dir / "models" / f"dqn_{reward_mode}_ep{ep}.pt")
            agent.save(ckpt)
            print(f"  ✓ Checkpoint → {ckpt}")

    logger.close()
    agent.save(str(results_dir / "models" / f"dqn_{reward_mode}_final.pt"))
    print(f"\n  Training complete. Best reward: {logger.best_reward:.2f}")
    print(f"  Log → {results_dir / 'logs' / log_name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN agent on Lava Escape")
    parser.add_argument("--reward",   default="shaped",
                        choices=["shaped", "naive_food", "naive_survival"])
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--device",   default="cpu",
                        choices=["cpu", "cuda", "mps"])
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    train(
        reward_mode = args.reward,
        episodes    = args.episodes,
        device      = args.device,
        seed        = args.seed,
    )
