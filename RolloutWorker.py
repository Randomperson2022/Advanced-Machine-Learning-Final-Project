import numpy as np
import torch


class RolloutWorker:
    """Collect on-policy transitions from one Gymnasium environment."""

    def __init__(self, env, agent, device, seed=None):
        self.env = env
        self.agent = agent
        self.device = device
        self.seed = seed
        self.observation = None
        self.episode_return = 0.0
        self._race_restarted_on_last_step = False

    def _value(self, observation):
        observation_tensor = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            _, value = self.agent(observation_tensor)
        return float(value.item())

    def collect(self, steps):
        if steps <= 0:
            raise ValueError("steps must be greater than zero")

        if self.observation is None:
            self.observation, _ = self.env.reset(seed=self.seed)
            self.seed = None
            self.observation = np.asarray(self.observation, dtype=np.float32)

        observations = []
        actions = []
        log_probabilities = []
        rewards = []
        values = []
        next_values = []
        terminated_flags = []
        done_flags = []
        episode_returns = []

        self.agent.eval()
        for _ in range(steps):
            observation = self.observation.copy()
            observation_tensor = torch.as_tensor(
                observation, dtype=torch.float32, device=self.device
            ).unsqueeze(0)

            with torch.no_grad():
                action, log_probability, value = self.agent.get_action(
                    observation_tensor
                )

            action_array = action.squeeze(0).cpu().numpy()
            next_observation, reward, terminated, truncated, _ = self.env.step(
                action_array
            )
            next_observation = np.asarray(next_observation, dtype=np.float32)
            done = bool(terminated or truncated)

            observations.append(observation)
            actions.append(action_array)
            log_probabilities.append(float(log_probability.item()))
            rewards.append(float(reward))
            values.append(float(value.item()))
            next_values.append(
                0.0 if terminated else self._value(next_observation)
            )
            terminated_flags.append(bool(terminated))
            done_flags.append(done)

            self.episode_return += float(reward)
            if done:
                episode_returns.append(self.episode_return)
                self.episode_return = 0.0
                self.observation, _ = self.env.reset()
                self.observation = np.asarray(self.observation, dtype=np.float32)
                self._race_restarted_on_last_step = True
            else:
                self.observation = next_observation
                self._race_restarted_on_last_step = False

        return {
            "observations": torch.as_tensor(np.asarray(observations)),
            "actions": torch.as_tensor(np.asarray(actions)),
            "log_probabilities": torch.as_tensor(
                np.asarray(log_probabilities, dtype=np.float32)
            ),
            "rewards": torch.as_tensor(np.asarray(rewards, dtype=np.float32)),
            "values": torch.as_tensor(np.asarray(values, dtype=np.float32)),
            "next_values": torch.as_tensor(np.asarray(next_values, dtype=np.float32)),
            "terminated": torch.as_tensor(
                np.asarray(terminated_flags, dtype=np.float32)
            ),
            "dones": torch.as_tensor(
                np.asarray(done_flags, dtype=np.float32)
            ),
            "episode_returns": episode_returns,
        }

    def respawn_at_checkpoint_for_update(self):
        if self.observation is None:
            raise RuntimeError("Collect a rollout before respawning")
        if self._race_restarted_on_last_step:
            self._race_restarted_on_last_step = False
            return None

        interrupted_episode_return = self.episode_return
        self.observation, _ = self.env.respawn_at_checkpoint()
        self.observation = np.asarray(self.observation, dtype=np.float32)
        self.episode_return = 0.0
        return interrupted_episode_return
