"""
Training entry for Tank Battle Q-Learning.
"""
import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from engine import GameEngine, MapType
from qlearning import (
    DEFAULT_MAX_STEPS,
    DISCOUNT_FACTOR,
    EPSILON_DECAY_PER_EPISODE,
    EPSILON_MIN,
    EPSILON_START,
    GRID_SIZE_X,
    GRID_SIZE_Y,
    LEARNING_RATE,
    QLearningAgent,
    QTrainer,
    StateDiscretizer,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train tabular Q-learning agents for tank battle.")
    parser.add_argument("--episodes", type=int, default=2000, help="Training episodes.")
    parser.add_argument("--eval-freq", type=int, default=200, help="Evaluation frequency.")
    parser.add_argument("--save-freq", type=int, default=1000, help="Checkpoint frequency.")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Max steps per episode.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument("--map-type", choices=[MapType.OPEN, MapType.MAZE, MapType.OBSTACLES], default=MapType.OPEN)
    parser.add_argument("--log-dir", type=str, default="./logs", help="Training log dir.")
    parser.add_argument("--model-dir", type=str, default="./models", help="Final model dir.")
    return parser.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 60)
    print("Tank Battle Q-Learning - Training")
    print("=" * 60)
    print(f"[INFO] seed={args.seed} episodes={args.episodes} max_steps={args.max_steps}")

    env = GameEngine(
        width=800,
        height=600,
        num_tanks=2,
        map_type=args.map_type,
        max_steps=args.max_steps,
    )

    discretizer = StateDiscretizer(
        map_width=env.width,
        map_height=env.height,
        grid_size_x=GRID_SIZE_X,
        grid_size_y=GRID_SIZE_Y,
    )
    print(f"[INFO] discretizer={GRID_SIZE_X}x{GRID_SIZE_Y}")

    agents = []
    for i in range(env.num_tanks):
        agent = QLearningAgent(
            agent_id=i,
            state_discretizer=discretizer,
            action_dim=6,
            learning_rate=LEARNING_RATE,
            discount_factor=DISCOUNT_FACTOR,
            epsilon=EPSILON_START,
            epsilon_min=EPSILON_MIN,
            epsilon_decay=EPSILON_DECAY_PER_EPISODE,
            random_tie_break=True,
        )
        agents.append(agent)

    trainer = QTrainer(env, agents, log_dir=args.log_dir)
    trainer.train(num_episodes=args.episodes, eval_freq=args.eval_freq, save_freq=args.save_freq)

    os.makedirs(args.model_dir, exist_ok=True)
    for agent in agents:
        path = os.path.join(args.model_dir, f"q_agent_{agent.agent_id}_final.pkl")
        agent.save(path)
    print("[DONE] Final models saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

