import torch
import torch.nn as nn
from torch.distributions import Normal


class TrackmaniaAgent(nn.Module):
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
        action = torch.tanh(raw_action)

        log_prob = distribution.log_prob(raw_action).sum(dim=-1)
        log_prob -= torch.log(1 - action.square() + 1e-6).sum(dim=-1)

        return action, log_prob, value

    def evaluate_actions(
        self,
        observation: torch.Tensor,
        actions: torch.Tensor,
    ):
        distribution, value = self(observation)
        raw_actions = torch.atanh(actions.clamp(-1 + 1e-6, 1 - 1e-6))

        log_prob = distribution.log_prob(raw_actions).sum(dim=-1)
        log_prob -= torch.log(1 - actions.square() + 1e-6).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)

        return log_prob, entropy, value