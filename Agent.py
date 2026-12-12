import torch
import torch.nn as nn
from torch.distributions import Normal


class TrackmaniaAgent(nn.Module):
    minimum_throttle = 0.0

    def __init__(self, observation_size: int, action_size: int):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(observation_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.policy_mean = nn.Linear(256, action_size)
        self.log_std = nn.Parameter(torch.zeros(action_size))
        self.value = nn.Linear(256, 1)

    def forward(self, observation: torch.Tensor):
        features = self.shared(observation.float())
        mean = self.policy_mean(features)
        std = self.log_std.exp().expand_as(mean)
        value = self.value(features).squeeze(-1)
        return Normal(mean, std), value

    def get_action(self, observation: torch.Tensor):
        distribution, value = self(observation)
        raw_action = distribution.sample()
        steering = torch.tanh(raw_action[..., 0])
        throttle_fraction = torch.sigmoid(raw_action[..., 1])
        throttle = self.minimum_throttle + (
            1.0 - self.minimum_throttle
        ) * throttle_fraction
        action = torch.stack((steering, throttle), dim=-1)

        log_prob = distribution.log_prob(raw_action).sum(dim=-1)
        log_prob -= torch.log(1 - steering.square() + 1e-6)
        log_prob -= torch.log(
            (1.0 - self.minimum_throttle)
            * throttle_fraction
            * (1 - throttle_fraction)
            + 1e-6
        )

        return action, log_prob, value

    def evaluate_actions(
        self,
        observation: torch.Tensor,
        actions: torch.Tensor,
    ):
        distribution, value = self(observation)
        steering = actions[..., 0]
        throttle = actions[..., 1]
        throttle_fraction = (
            (throttle - self.minimum_throttle)
            / (1.0 - self.minimum_throttle)
        ).clamp(1e-6, 1 - 1e-6)
        raw_steering = torch.atanh(steering.clamp(-1 + 1e-6, 1 - 1e-6))
        raw_throttle = torch.logit(throttle_fraction)
        raw_actions = torch.stack((raw_steering, raw_throttle), dim=-1)

        log_prob = distribution.log_prob(raw_actions).sum(dim=-1)
        log_prob -= torch.log(1 - steering.square() + 1e-6)
        log_prob -= torch.log(
            (1.0 - self.minimum_throttle)
            * throttle_fraction
            * (1 - throttle_fraction)
            + 1e-6
        )
        entropy = distribution.entropy().sum(dim=-1)

        return log_prob, entropy, value