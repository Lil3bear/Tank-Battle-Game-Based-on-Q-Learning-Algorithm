"""
Q-Learning trainer.
"""
import json
import os
from typing import Dict, List

import numpy as np
from tqdm import tqdm


class QTrainer:
    """Train and evaluate Q-learning agents in self-play."""

    def __init__(self, env, agents: List, log_dir: str = "./logs"):
        self.env = env
        self.agents = agents
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        self.episode_rewards = {agent.agent_id: [] for agent in agents}
        self.episode_lengths = []
        self.win_rates = {agent.agent_id: [] for agent in agents}
        self.episode_behavior = []

    def train(self, num_episodes: int, eval_freq: int = 100, save_freq: int = 500):
        print(f"开始 Q-Learning 训练: {num_episodes} 回合")
        print("=" * 50)

        for episode in tqdm(range(num_episodes)):
            episode_reward = {agent.agent_id: 0.0 for agent in self.agents}
            action_counts = {
                agent.agent_id: {i: 0 for i in range(getattr(agent, "action_dim", 6))}
                for agent in self.agents
            }
            event_counts = {"move": 0, "move_blocked": 0, "fire": 0, "hit": 0, "kill": 0, "idle_actions": 0}

            self.env.reset()
            done = False
            step_count = 0

            while not done:
                actions = {}
                observations = {}

                for agent in self.agents:
                    obs = self.env.get_observation(agent.agent_id)
                    observations[agent.agent_id] = obs
                    action = agent.act(obs, training=True)
                    actions[agent.agent_id] = action
                    if agent.agent_id in action_counts:
                        action_counts[agent.agent_id][action] = action_counts[agent.agent_id].get(action, 0) + 1
                    if action == 5:
                        event_counts["idle_actions"] += 1

                _, rewards, done, info = self.env.step(actions)

                for ev in info.get("events", []):
                    ev_type = ev.get("type")
                    if ev_type in event_counts:
                        event_counts[ev_type] += 1

                for agent in self.agents:
                    if agent.agent_id not in rewards:
                        continue
                    obs = observations[agent.agent_id]
                    action = actions[agent.agent_id]
                    reward = rewards[agent.agent_id]
                    next_obs = self.env.get_observation(agent.agent_id)
                    agent.learn(obs, action, reward, next_obs, done)
                    episode_reward[agent.agent_id] += reward

                step_count += 1

            for agent in self.agents:
                self.episode_rewards[agent.agent_id].append(episode_reward[agent.agent_id])
                agent.episodes += 1
                if hasattr(agent, "end_episode"):
                    agent.end_episode()

            self.episode_lengths.append(step_count)

            winner = info.get("winner")
            if winner is not None:
                for agent in self.agents:
                    win = 1.0 if agent.agent_id == winner else 0.0
                    if len(self.win_rates[agent.agent_id]) == 0:
                        self.win_rates[agent.agent_id].append(win)
                    else:
                        prev_rate = self.win_rates[agent.agent_id][-1]
                        new_rate = 0.99 * prev_rate + 0.01 * win
                        self.win_rates[agent.agent_id].append(new_rate)

            total_agent_steps = max(step_count * len(self.agents), 1)
            move_total = event_counts["move"] + event_counts["move_blocked"]
            behavior = {
                "episode": episode + 1,
                "move_block_ratio": event_counts["move_blocked"] / max(move_total, 1),
                "fire_per_agent_step": event_counts["fire"] / total_agent_steps,
                "idle_action_ratio": event_counts["idle_actions"] / total_agent_steps,
                "event_counts": event_counts,
                "action_counts": action_counts,
            }
            self.episode_behavior.append(behavior)

            if (episode + 1) % eval_freq == 0:
                self._evaluate(episode + 1)

            if (episode + 1) % save_freq == 0:
                self._save_models(episode + 1)

        print("\n训练完成")
        self._save_training_log()

    def _evaluate(self, episode: int, num_eval_episodes: int = 10):
        print(f"\n[Episode {episode}] 评估中...")

        eval_rewards = {agent.agent_id: [] for agent in self.agents}
        eval_wins = {agent.agent_id: 0 for agent in self.agents}

        for _ in range(num_eval_episodes):
            self.env.reset()
            done = False
            episode_reward = {agent.agent_id: 0.0 for agent in self.agents}

            while not done:
                actions = {}
                for agent in self.agents:
                    obs = self.env.get_observation(agent.agent_id)
                    actions[agent.agent_id] = agent.act(obs, training=False)

                _, rewards, done, info = self.env.step(actions)

                for agent in self.agents:
                    if agent.agent_id in rewards:
                        episode_reward[agent.agent_id] += rewards[agent.agent_id]

            for agent in self.agents:
                eval_rewards[agent.agent_id].append(episode_reward[agent.agent_id])
                if info.get("winner") == agent.agent_id:
                    eval_wins[agent.agent_id] += 1

        for agent in self.agents:
            avg_reward = np.mean(eval_rewards[agent.agent_id])
            win_rate = eval_wins[agent.agent_id] / num_eval_episodes
            stats = agent.get_statistics()
            print(f"  Agent {agent.agent_id}:")
            print(f"    平均奖励: {avg_reward:.2f}")
            print(f"    胜率: {win_rate:.2%}")
            print(f"    Q表状态数: {stats['n_states']}")
            print(f"    平均Q值: {stats['avg_q_value']:.4f}")
            print(f"    Epsilon: {stats['epsilon']:.4f}")

    def _save_models(self, episode: int):
        for agent in self.agents:
            save_path = os.path.join(self.log_dir, f"q_agent_{agent.agent_id}_ep{episode}.pkl")
            agent.save(save_path)

    def _save_training_log(self):
        log_data = {
            "episode_rewards": {str(k): [float(v) for v in vals] for k, vals in self.episode_rewards.items()},
            "episode_lengths": [int(v) for v in self.episode_lengths],
            "win_rates": {str(k): [float(v) for v in vals] for k, vals in self.win_rates.items()},
            "episode_behavior": self.episode_behavior,
        }

        log_path = os.path.join(self.log_dir, "training_log.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)

        print(f"训练日志已保存到 {log_path}")

