"""
Tabular Q-Learning agent.
"""
import os
import pickle
from typing import Dict

import numpy as np

from .state_discretizer import StateDiscretizer


class QLearningAgent:
    """Tabular Q-Learning agent with epsilon-greedy exploration."""

    def __init__(
        self,
        agent_id: int,
        state_discretizer: StateDiscretizer,
        action_dim: int = 6,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        init_q: float = 0.0,
        random_tie_break: bool = True,
    ):
        self.agent_id = agent_id
        self.state_discretizer = state_discretizer
        self.action_dim = action_dim

        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.init_q = init_q
        self.random_tie_break = random_tie_break

        # {state_id: np.ndarray(action_dim)}
        self.q_table = {}

        self.total_steps = 0
        self.episodes = 0
        self.is_trained = True
        self.last_state_known = False

    def _random_action(self) -> int:
        # Bias exploration to movement/fire and avoid excessive idle.
        probs = np.array([0.22, 0.22, 0.22, 0.22, 0.10, 0.02], dtype=np.float64)
        probs /= probs.sum()
        return int(np.random.choice(np.arange(self.action_dim), p=probs))

    def get_q_values(self, state_id: int) -> np.ndarray:
        """Get Q(s, *), initializing lazily for unseen states."""
        if state_id not in self.q_table:
            # Tiny noise breaks deterministic tie-to-action-0 when Q values are equal.
            self.q_table[state_id] = np.full(self.action_dim, self.init_q, dtype=np.float64)
            self.q_table[state_id] += np.random.uniform(-1e-6, 1e-6, size=self.action_dim)
        return self.q_table[state_id]

    def _greedy_action(self, q_values: np.ndarray) -> int:
        if not self.random_tie_break:
            return int(np.argmax(q_values))

        max_q = np.max(q_values)
        best = np.flatnonzero(np.isclose(q_values, max_q))
        return int(np.random.choice(best))

    def act(self, features: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.

        For unseen states in evaluation mode, pick a random action instead of
        deterministic argmax(zeros)->0, which is a frequent source of corner lock.
        """
        state_id = self.state_discretizer.discretize(features)
        state_known = state_id in self.q_table
        self.last_state_known = state_known

        if training and np.random.random() < self.epsilon:
            return self._random_action()

        if not state_known and not training:
            return self._random_action()

        q_values = self.get_q_values(state_id)
        return self._greedy_action(q_values)

    def is_known_state(self, features: np.ndarray) -> bool:
        state_id = self.state_discretizer.discretize(features)
        return state_id in self.q_table

    def learn(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> Dict[str, float]:
        """
        Q update:
        Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
        """
        self.total_steps += 1

        state_id = self.state_discretizer.discretize(state)
        next_state_id = self.state_discretizer.discretize(next_state)

        q_values = self.get_q_values(state_id)
        current_q = q_values[action]

        if done:
            target_q = reward
        else:
            next_q_values = self.get_q_values(next_state_id)
            target_q = reward + self.gamma * np.max(next_q_values)

        q_values[action] = current_q + self.alpha * (target_q - current_q)
        self.q_table[state_id] = q_values

        return {
            "q_value": float(current_q),
            "target_q": float(target_q),
            "td_error": float(abs(target_q - current_q)),
            "epsilon": float(self.epsilon),
        }

    def end_episode(self):
        """Decay epsilon once per episode."""
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        """Save Q table and metadata."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "q_table": self.q_table,
                    "agent_id": self.agent_id,
                    "alpha": self.alpha,
                    "gamma": self.gamma,
                    "epsilon": self.epsilon,
                    "total_steps": self.total_steps,
                    "episodes": self.episodes,
                    "discretizer": {
                        "map_width": self.state_discretizer.map_width,
                        "map_height": self.state_discretizer.map_height,
                        "grid_size_x": self.state_discretizer.grid_size_x,
                        "grid_size_y": self.state_discretizer.grid_size_y,
                    },
                },
                f,
            )

        print(f"Q表已保存: {path}")
        print(f"  状态数: {len(self.q_table)}")
        print(f"  总步数: {self.total_steps}")

    def load(self, path: str):
        """Load Q table and metadata."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        self.q_table = data["q_table"]
        self.agent_id = data["agent_id"]
        self.alpha = data["alpha"]
        self.gamma = data["gamma"]
        self.epsilon = data.get("epsilon", self.epsilon_min)
        self.total_steps = data.get("total_steps", 0)
        self.episodes = data.get("episodes", 0)

        meta = data.get("discretizer")
        if meta is not None:
            mismatch = (
                meta.get("grid_size_x") != self.state_discretizer.grid_size_x
                or meta.get("grid_size_y") != self.state_discretizer.grid_size_y
                or meta.get("map_width") != self.state_discretizer.map_width
                or meta.get("map_height") != self.state_discretizer.map_height
            )
            if mismatch:
                print("[WARN] Model discretizer does not match current runtime discretizer.")
                print(
                    "[WARN] Model:",
                    meta,
                    "Runtime:",
                    {
                        "map_width": self.state_discretizer.map_width,
                        "map_height": self.state_discretizer.map_height,
                        "grid_size_x": self.state_discretizer.grid_size_x,
                        "grid_size_y": self.state_discretizer.grid_size_y,
                    },
                )
        else:
            # Backward compatibility: old checkpoints may not have discretizer metadata.
            # Heuristic warning: key range larger than runtime state space strongly
            # indicates mismatched discretization.
            if self.q_table:
                max_state_id = max(self.q_table.keys())
                if max_state_id >= self.state_discretizer.total_states:
                    print("[WARN] Loaded model has state IDs outside current discretizer range.")
                    print(
                        f"[WARN] max_state_id={max_state_id}, runtime_total_states={self.state_discretizer.total_states}. "
                        "Model/discretizer may be mismatched."
                    )

        print(f"Q表已加载: {path}")
        print(f"  状态数: {len(self.q_table)}")
        print(f"  总步数: {self.total_steps}")

    def get_statistics(self) -> Dict:
        """Get table statistics."""
        if not self.q_table:
            return {
                "n_states": 0,
                "avg_q_value": 0.0,
                "max_q_value": 0.0,
                "min_q_value": 0.0,
            }

        all_q_values = np.concatenate([q for q in self.q_table.values()])
        return {
            "n_states": len(self.q_table),
            "avg_q_value": float(np.mean(all_q_values)),
            "max_q_value": float(np.max(all_q_values)),
            "min_q_value": float(np.min(all_q_values)),
            "total_steps": self.total_steps,
            "epsilon": self.epsilon,
        }
