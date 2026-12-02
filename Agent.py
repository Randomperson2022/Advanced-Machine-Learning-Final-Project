from tmrl.training import TrainingAgent
import torch

class TrackManiaAgent(TrainingAgent):
    def __init__(self, Env):
        super().__init__(Env)
        self.policy = torch.nn.Linear(Env.observation_space.shape[0], Env.action_space.n)