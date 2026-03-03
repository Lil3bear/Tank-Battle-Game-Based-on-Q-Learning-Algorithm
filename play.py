"""
Tank Battle Q-Learning demo runner.

Supports both interactive mode selection and non-interactive CLI mode for
automated recording.
"""
import argparse
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from engine import GameEngine, MapType
from qlearning import DEFAULT_MAX_STEPS, GRID_SIZE_X, GRID_SIZE_Y, HumanAgent, QLearningAgent, StateDiscretizer
from ui import GameUI, Renderer


def parse_args():
    parser = argparse.ArgumentParser(description="Run Tank Battle Q-Learning demo.")
    parser.add_argument(
        "--mode",
        choices=["1", "2", "3"],
        default="",
        help="1=AI vs AI, 2=Human vs AI, 3=Human vs Human. Empty means interactive input.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=0,
        help="Number of episodes to run. 0 means keep running until window closed.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=0.0,
        help="Run time limit in seconds. 0 means no time limit.",
    )
    parser.add_argument("--width", type=int, default=800, help="Map width.")
    parser.add_argument("--height", type=int, default=600, help="Map height.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Max steps per episode.",
    )
    parser.add_argument(
        "--map-type",
        choices=[MapType.OPEN, MapType.MAZE, MapType.OBSTACLES],
        default=MapType.OPEN,
        help="Map type.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.01,
        help="Exploration rate for AI agents in demo mode.",
    )
    parser.add_argument("--seed", type=int, default=-1, help="Random seed. -1 means no fixed seed.")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="./models",
        help="Directory that contains q_agent_*_final.pkl models.",
    )
    return parser.parse_args()


def resolve_mode(cli_mode: str) -> str:
    if cli_mode:
        return cli_mode

    print("\nGame Mode:")
    print("1. AI vs AI (watch trained Q-learning agents)")
    print("2. Human vs AI (player vs trained Q-learning)")
    print("3. Human vs Human")
    return input("\nChoose mode (1-3, default 1): ").strip() or "1"


def maybe_seed(seed: int):
    if seed >= 0:
        random.seed(seed)
        np.random.seed(seed)
        print(f"[INFO] Seed set to {seed}")


def build_agents(mode: str, env: GameEngine, discretizer: StateDiscretizer, epsilon: float, model_dir: str):
    agents = []

    if mode == "1":
        print("\n=== AI vs AI Mode ===")
        for i in range(env.num_tanks):
            agent = QLearningAgent(
                agent_id=i,
                state_discretizer=discretizer,
                action_dim=6,
                epsilon=epsilon,
            )
            model_path = os.path.join(model_dir, f"q_agent_{i}_final.pkl")
            if os.path.exists(model_path):
                agent.load(model_path)
                agent.epsilon = epsilon
                print(f"[INFO] Loaded model: {model_path}")
            else:
                print(f"[WARN] Model not found for agent {i}, using random policy.")
            agents.append(agent)
        return agents

    if mode == "2":
        print("\n=== Human vs AI Mode ===")
        human_agent = HumanAgent(agent_id=0)
        agents.append(human_agent)
        print("\n" + human_agent.get_control_info())

        ai_agent = QLearningAgent(
            agent_id=1,
            state_discretizer=discretizer,
            action_dim=6,
            epsilon=epsilon,
        )
        model_path = os.path.join(model_dir, "q_agent_1_final.pkl")
        if os.path.exists(model_path):
            ai_agent.load(model_path)
            ai_agent.epsilon = epsilon
            print(f"\n[INFO] Loaded model: {model_path}")
        else:
            print("\n[WARN] AI model not found, using random policy.")
        agents.append(ai_agent)
        return agents

    if mode == "3":
        print("\n=== Human vs Human Mode ===")
        human1 = HumanAgent(agent_id=0)
        human2 = HumanAgent(agent_id=1)
        agents.append(human1)
        agents.append(human2)
        print("\n" + human1.get_control_info())
        print("\n" + human2.get_control_info())
        return agents

    raise ValueError(f"Invalid mode: {mode}")


def main():
    args = parse_args()
    maybe_seed(args.seed)

    print("=" * 60)
    print("Tank Battle Q-Learning - Demo")
    print("=" * 60)

    mode = resolve_mode(args.mode)
    if mode not in {"1", "2", "3"}:
        print("[ERROR] Invalid mode.")
        return 1

    env = GameEngine(
        width=args.width,
        height=args.height,
        num_tanks=2,
        map_type=args.map_type,
        max_steps=args.max_steps,
    )
    print(f"\n[INFO] Environment: {env.width}x{env.height}, max_steps={env.max_steps}")

    discretizer = StateDiscretizer(
        map_width=env.width,
        map_height=env.height,
        grid_size_x=GRID_SIZE_X,
        grid_size_y=GRID_SIZE_Y,
    )

    agents = build_agents(mode, env, discretizer, args.epsilon, args.model_dir)

    renderer = Renderer(env.width, env.height)
    game_ui = GameUI(env, renderer)

    print("\n" + "=" * 60)
    print("Demo started. Close window to exit.")
    print("=" * 60)

    episode = 0
    total_wins = {i: 0 for i in range(env.num_tanks)}
    episode_limit = args.episodes if args.episodes > 0 else None
    start_time = time.time()

    while game_ui.running and (episode_limit is None or episode < episode_limit):
        if args.seconds > 0 and (time.time() - start_time) >= args.seconds:
            print(f"\n[INFO] Time limit reached: {args.seconds:.1f}s")
            break

        episode += 1
        print(f"\n[EPISODE] {episode}")
        rewards, info = game_ui.run_episode(agents, render=True)

        print("[RESULT] Episode finished:")
        for agent_id, reward in rewards.items():
            agent_type = "Human" if isinstance(agents[agent_id], HumanAgent) else "Q-Learning AI"
            print(f"  {agent_type} (Agent {agent_id}): total_reward={reward:.2f}")

        winner = info.get("winner")
        if winner is not None:
            total_wins[winner] += 1
            winner_type = "Human" if isinstance(agents[winner], HumanAgent) else "Q-Learning AI"
            print(f"  Winner: {winner_type} (Agent {winner})")
        else:
            print("  Winner: None")

        print(f"[SUMMARY] winner={winner} step={info.get('step')}")

        if episode % 5 == 0:
            print(f"\n[STATS] After {episode} episodes:")
            for agent_id, wins in total_wins.items():
                win_rate = wins / episode * 100.0
                agent_type = "Human" if isinstance(agents[agent_id], HumanAgent) else "Q-Learning AI"
                print(f"  {agent_type} (Agent {agent_id}): {wins}/{episode} ({win_rate:.1f}%)")

    game_ui.close()

    print("\n[FINAL] Demo ended.")
    if episode > 0:
        print(f"[FINAL] Episodes played: {episode}")
        for agent_id, wins in total_wins.items():
            win_rate = wins / episode * 100.0
            agent_type = "Human" if isinstance(agents[agent_id], HumanAgent) else "Q-Learning AI"
            print(f"  {agent_type} (Agent {agent_id}): {wins}/{episode} ({win_rate:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
