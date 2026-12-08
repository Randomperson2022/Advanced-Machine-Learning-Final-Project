from Env import make_env


def main():
    env = make_env()
    try:
        observation, info = env.reset()
        print("Observation space:", env.observation_space)
        print("Action space:", env.action_space)
    finally:
        env.close()


if __name__ == "__main__":
    main()