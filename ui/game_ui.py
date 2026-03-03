"""
Game UI loop wrapper.
"""
from .renderer import Renderer


class GameUI:
    """Manage rendering and action loop for one episode."""

    def __init__(self, env, renderer: Renderer = None):
        self.env = env
        self.renderer = renderer or Renderer(env.width, env.height)
        self.running = True

    def run_episode(self, agents: list, render: bool = True):
        state = self.env.reset()
        done = False
        total_rewards = {agent.agent_id: 0.0 for agent in agents}

        while not done and self.running:
            if render:
                self.running = self.renderer.handle_events()

            actions = {}
            for agent in agents:
                obs = self.env.get_observation(agent.agent_id)
                # In play/demo mode use exploitation for trained agents.
                # HumanAgent.act does not accept `training`.
                try:
                    actions[agent.agent_id] = agent.act(obs, training=False)
                except TypeError:
                    actions[agent.agent_id] = agent.act(obs)

            state, rewards, done, info = self.env.step(actions)

            for agent_id, reward in rewards.items():
                if agent_id in total_rewards:
                    total_rewards[agent_id] += reward

            if render:
                self.renderer.render(state)

        return total_rewards, info

    def close(self):
        self.renderer.close()

