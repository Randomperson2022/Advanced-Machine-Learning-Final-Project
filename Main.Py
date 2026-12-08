import numpy as np
from Env import make_env


def main():
    env = make_env()
    try:
        observation, info = env.reset()
        print("Reset succeeded")
        print("Observation space:", env.observation_space)
        print("Action space:", env.action_space)
        print("Observation type:", type(observation))
        print("Info:", info)

        # Try a neutral action for TrackMania's continuous controls.
        action = np.zeros(
            env.action_space.shape,
            dtype=env.action_space.dtype,
        )
        if not env.action_space.contains(action):
            raise ValueError(f"Neutral action is outside the action space: {action}")

        observation, reward, terminated, truncated, info = env.step(action)
        print("Step succeeded")
        print("Reward:", reward)
        print("Terminated/truncated:", terminated, truncated)
    finally:
        env.close()


if __name__ == "__main__":
    main()