"""
Q-Learning Training Loop for Lava Escape RL.

Runs tabular Q-learning for a configurable number of episodes,
logging per-episode metrics to CSV and saving the Q-table
at regular checkpoints.

Usage:
    python training/train_q.py                       # shaped reward
    python training/train_q.py --reward naive_food   # Goodhart demo
    python training/train_q.py --strategy softmax    # softmax exploration
    python training/train_q.py --episodes 2000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

# ── Path setup so modules resolve correctly ──────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env.lava_escape_env import LavaEscapeEnv
from agents.q_learning import QLearningAgent
from training.logger import EpisodeLogger


def load_config(path: str = "config.yaml") -> dict:
    config_path = Path(__file__).resolve().parent.parent / path
    with open(config_path) as f:
        return yaml.safe_load(f)


def train(
    reward_mode: str = "shaped",
    strategy:    str = "epsilon_greedy",
    episodes:    int | None = None,
    seed:        int = 42,
) -> None:
    """
    Main Q-learning training loop.

    For each episode:
        1. Reset environment → get initial observation s_0
        2. For each step t:
            a. Select action a_t via exploration strategy
            b. Execute a_t → (s_{t+1}, r_t, done)
            c. Update Q-table: Q(s_t, a_t) ← Q + α[r + γ·maxQ' - Q]
            d. s_t ← s_{t+1}
        3. Decay ε
        4. Log episode statistics

    Args:
        reward_mode: 'shaped' | 'naive_food' | 'naive_survival'
        strategy:    'epsilon_greedy' | 'softmax'
        episodes:    Override config episode count.
        seed:        RNG seed for reproducibility.
    """
    cfg      = load_config()
    q_cfg    = cfg.get("q_learning", {})
    log_cfg  = cfg.get("logging", {})

    n_episodes = episodes or q_cfg.get("episodes", 5000)
    log_every  = log_cfg.get("log_every", 50)
    save_every = log_cfg.get("save_model_every", 500)
    results_dir = Path(__file__).resolve().parent.parent.parent / "results"

    # ── Environment ──────────────────────────────────────────────────────
    env = LavaEscapeEnv(cfg, reward_mode=reward_mode)
    obs, _ = env.reset(seed=seed)
    max_steps = cfg["environment"].get("max_steps", 500)

    # ── Agent ────────────────────────────────────────────────────────────
    agent = QLearningAgent(
        alpha         = q_cfg.get("alpha",          0.1),
        gamma         = q_cfg.get("gamma",          0.99),
        epsilon_start = q_cfg.get("epsilon_start",  1.0),
        epsilon_end   = q_cfg.get("epsilon_end",    0.05),
        epsilon_decay = q_cfg.get("epsilon_decay",  0.995),
        strategy      = strategy,
    )

    # ── Logger ───────────────────────────────────────────────────────────
    log_name = f"q_{reward_mode}_{strategy}.csv"
    logger   = EpisodeLogger(
        filepath    = str(results_dir / "logs" / log_name),
        agent_type  = "q_learning",
        reward_mode = reward_mode,
    )

    print(f"\n{'='*60}")
    print(f"  Q-Learning Training — {reward_mode} reward | {strategy}")
    print(f"  Episodes : {n_episodes}")
    print(f"  Seed     : {seed}")
    print(f"{'='*60}\n")

    # ── Training loop ────────────────────────────────────────────────────
    recent_rewards = []
    t_start = time.time()

    for ep in tqdm(range(1, n_episodes + 1), desc="Training", ncols=80):
        obs, _ = env.reset(seed=seed + ep)
        ep_reward      = 0.0
        ep_steps       = 0
        exit_success   = False

        done = truncated = False
        while not (done or truncated):
            action   = agent.select_action(obs)
            next_obs, reward, done, truncated, info = env.step(action)

            agent.update(obs, action, reward, next_obs, done or truncated)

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
            q_table_size   = agent.get_q_table_size(),
        )

        recent_rewards.append(ep_reward)
        if len(recent_rewards) > 100:
            recent_rewards.pop(0)

        # Console summary
        if ep % log_every == 0:
            avg_r = np.mean(recent_rewards)
            elapsed = time.time() - t_start
            print(
                f"  ep {ep:5d} | avg_reward={avg_r:8.2f} | "
                f"ε={agent.epsilon:.3f} | Q-states={agent.get_q_table_size()} | "
                f"t={elapsed:.0f}s"
            )

        # Save checkpoint
        if ep % save_every == 0:
            ckpt_path = str(results_dir / "models" / f"q_{reward_mode}_ep{ep}.pkl")
            agent.save(ckpt_path)
            print(f"  ✓ Saved checkpoint → {ckpt_path}")

    logger.close()
    # Final save
    agent.save(str(results_dir / "models" / f"q_{reward_mode}_final.pkl"))
    print(f"\n  Training complete. Best reward: {logger.best_reward:.2f}")
    print(f"  Log saved to: {results_dir / 'logs' / log_name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Q-learning agent on Lava Escape")
    parser.add_argument("--reward",   default="shaped",
                        choices=["shaped", "naive_food", "naive_survival"])
    parser.add_argument("--strategy", default="epsilon_greedy",
                        choices=["epsilon_greedy", "softmax"])
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    train(
        reward_mode = args.reward,
        strategy    = args.strategy,
        episodes    = args.episodes,
        seed        = args.seed,
    )
