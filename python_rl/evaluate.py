"""
Evaluation Script — Lava Escape RL.

Loads a trained agent, runs N evaluation episodes (greedy policy, ε=0),
and reports:
  - Mean / std total return
  - Exit success rate
  - Mean survival time
  - Mean food collected
  - Mean lava contacts
  - Generates policy heatmap (Q-learning only)

Usage:
    python evaluate.py --agent q  --model results/models/q_shaped_final.pkl
    python evaluate.py --agent dqn --model results/models/dqn_shaped_final.pt
    python evaluate.py --agent q --model results/models/q_shaped_final.pkl --episodes 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from env.lava_escape_env import LavaEscapeEnv
from agents.q_learning import QLearningAgent
from agents.dqn import DQNAgent


def load_config() -> dict:
    config_path = Path(__file__).resolve().parent / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def evaluate_agent(
    agent_type:  str,
    model_path:  str,
    reward_mode: str = "shaped",
    n_episodes:  int = 100,
    seed:        int = 0,
    save_heatmap: bool = True,
) -> dict:
    """
    Run greedy evaluation of a trained agent.

    Returns a dict of aggregate metrics:
        mean_reward, std_reward, success_rate,
        mean_steps, mean_food, mean_lava
    """
    cfg = load_config()
    env = LavaEscapeEnv(cfg, reward_mode=reward_mode)
    results_dir = Path(__file__).resolve().parent.parent / "results"

    # ── Load agent ───────────────────────────────────────────────────────
    if agent_type == "q":
        agent = QLearningAgent()
        agent.load(model_path)
        print(f"\n  Loaded Q-table: {agent.get_q_table_size()} states")
    elif agent_type == "dqn":
        obs, _ = env.reset(seed=seed)
        obs_dim = obs.shape[0]
        agent = DQNAgent(obs_dim=obs_dim)
        agent.load(model_path)
        print(f"\n  Loaded DQN from: {model_path}")
    else:
        raise ValueError(f"Unknown agent_type: {agent_type}")

    # ── Evaluation loop ──────────────────────────────────────────────────
    rewards, steps_list, successes, foods, lavas = [], [], [], [], []

    print(f"  Running {n_episodes} greedy episodes...")
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_reward = 0.0
        ep_steps  = 0
        success   = False
        done = truncated = False

        while not (done or truncated):
            action = agent.select_action(obs, greedy=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += reward
            ep_steps  += 1
            if info.get("reached_exit", False):
                success = True

        rewards.append(ep_reward)
        steps_list.append(ep_steps)
        successes.append(int(success))
        foods.append(info.get("food_eaten", 0))
        lavas.append(info.get("lava_contacts", 0))

    metrics = {
        "mean_reward":   float(np.mean(rewards)),
        "std_reward":    float(np.std(rewards)),
        "success_rate":  float(np.mean(successes)) * 100,
        "mean_steps":    float(np.mean(steps_list)),
        "mean_food":     float(np.mean(foods)),
        "mean_lava":     float(np.mean(lavas)),
    }

    # ── Print report ─────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  EVALUATION REPORT  ({agent_type.upper()} | {reward_mode})")
    print(f"{'='*55}")
    print(f"  Episodes evaluated : {n_episodes}")
    print(f"  Mean return        : {metrics['mean_reward']:+.2f} ± {metrics['std_reward']:.2f}")
    print(f"  Exit success rate  : {metrics['success_rate']:.1f}%")
    print(f"  Mean steps/ep      : {metrics['mean_steps']:.1f}")
    print(f"  Mean food/ep       : {metrics['mean_food']:.2f}")
    print(f"  Mean lava contacts : {metrics['mean_lava']:.2f}")
    print(f"{'='*55}\n")

    # ── Policy heatmap for Q-learning ────────────────────────────────────
    if agent_type == "q" and save_heatmap:
        try:
            from visualization.policy_heatmap import plot_policy_heatmap
            env.reset(seed=seed)
            heatmap_path = str(results_dir / "plots" / f"policy_heatmap_{reward_mode}.png")
            plot_policy_heatmap(
                q_table  = agent._Q,
                grid     = env._grid,
                out_path = heatmap_path,
                title    = f"Learned Policy — Q-Learning ({reward_mode})",
            )
        except Exception as e:
            print(f"  [warn] Could not generate heatmap: {e}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained Lava Escape RL agent")
    parser.add_argument("--agent",    required=True, choices=["q", "dqn"])
    parser.add_argument("--model",    required=True, help="Path to saved model file")
    parser.add_argument("--reward",   default="shaped",
                        choices=["shaped", "naive_food", "naive_survival"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed",     type=int, default=0)
    args = parser.parse_args()

    evaluate_agent(
        agent_type  = args.agent,
        model_path  = args.model,
        reward_mode = args.reward,
        n_episodes  = args.episodes,
        seed        = args.seed,
    )
