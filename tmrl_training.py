# TMRL training file

# use --server, --trainer, --worker or --all to run. Also --test to run a test run without training

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

import tmrl.config.config_constants as cfg
from tmrl.custom.custom_algorithms import SpinupSacAgent
from tmrl.custom.custom_models import MLPActorCritic, SquashedGaussianMLPActor
from tmrl.memory import TorchMemory
from tmrl.networking import RolloutWorker, Server, Trainer
from tmrl.training_offline import TorchTrainingOffline
from tmrl.util import partial


# Must match TrackmaniaEnv.observation_space (checked when the worker starts).
OBSERVATION_SIZE = 19
OBSERVATION_SPACE = spaces.Box(
    low=-1.0, high=1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32
)
# tmrl's SAC actor squashes every action dimension to [-1, 1];
# ThrottleRescaleWrapper maps the throttle dimension to the env's [0, 1].
ACTION_SPACE = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

DEFAULT_RUN_NAME = "trackmania_tmrl_sac"


# === Environment ====================================================================


class ThrottleRescaleWrapper(gym.ActionWrapper):
    """Expose a symmetric [-1, 1]^2 action space to the SAC policy.

    Policy action (steer, t) -> env action (steer, (t + 1) / 2).
    """

    def __init__(self, env):
        super().__init__(env)
        self.action_space = ACTION_SPACE

    def action(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        steering = action[0]
        throttle = 0.5 * (action[1] + 1.0)
        env_action = np.array([steering, throttle], dtype=np.float32)
        low = self.env.action_space.low
        high = self.env.action_space.high
        return np.clip(env_action, low, high).astype(np.float32)


def make_tmrl_env(**env_kwargs):
    """Build the project env (imported lazily: it opens telemetry and a gamepad)."""
    from Env import make_env

    env = make_env(**env_kwargs)
    if env.observation_space.shape != OBSERVATION_SPACE.shape:
        env.close()
        raise RuntimeError(
            f"Env observation shape {env.observation_space.shape} does not match "
            f"OBSERVATION_SIZE={OBSERVATION_SIZE} in tmrl_training.py; update it "
            "and start a new --run-name."
        )
    return ThrottleRescaleWrapper(env)


def drop_info(prev_act, obs, rew, terminated, truncated, info):
    """Sample compressor: the trainer does not need the env's info dict."""
    return prev_act, obs, rew, terminated, truncated, {}


# === Replay memory ==================================================================


class TransitionMemory(TorchMemory):
    """Circular replay buffer of (obs, act, rew, next_obs, terminated, truncated).

    tmrl workers send samples as (act, new_obs, rew, terminated, truncated, info),
    where a reset sample has ``act is None``. Transitions are rebuilt by pairing
    each sample with the observation that preceded it in the same episode.
    """

    def __init__(
        self,
        device,
        nb_steps,
        sample_preprocessor=None,
        memory_size=1_000_000,
        batch_size=256,
        dataset_path="",
        crc_debug=False,
    ):
        capacity = int(memory_size)
        self._capacity = capacity
        self._size = 0
        self._next = 0
        self._prev_obs = None
        self._allocate(capacity)
        super().__init__(
            device=device,
            nb_steps=nb_steps,
            sample_preprocessor=sample_preprocessor,
            memory_size=capacity,
            batch_size=batch_size,
            dataset_path=dataset_path,
            crc_debug=crc_debug,
        )
        self.data = []  # unused: transitions live in the arrays below

    def _allocate(self, capacity):
        self._obs = np.zeros((capacity, OBSERVATION_SIZE), dtype=np.float32)
        self._next_obs = np.zeros((capacity, OBSERVATION_SIZE), dtype=np.float32)
        self._act = np.zeros((capacity, ACTION_SPACE.shape[0]), dtype=np.float32)
        self._rew = np.zeros(capacity, dtype=np.float32)
        self._terminated = np.zeros(capacity, dtype=np.float32)
        self._truncated = np.zeros(capacity, dtype=np.float32)

    _ARRAYS = ("_obs", "_next_obs", "_act", "_rew", "_terminated", "_truncated")

    def __getstate__(self):
        # Only pickle the filled part so early checkpoints stay small.
        state = self.__dict__.copy()
        for name in self._ARRAYS:
            state[name] = state[name][: self._size].copy()
        return state

    def __setstate__(self, state):
        stored = {name: state.pop(name) for name in self._ARRAYS}
        self.__dict__.update(state)
        self._allocate(self._capacity)
        for name, values in stored.items():
            getattr(self, name)[: len(values)] = values

    def __len__(self):
        return self._size

    def _add(self, obs, act, rew, next_obs, terminated, truncated):
        i = self._next
        self._obs[i] = obs
        self._act[i] = act
        self._rew[i] = rew
        self._next_obs[i] = next_obs
        self._terminated[i] = float(terminated)
        self._truncated[i] = float(truncated)
        self._next = (i + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def append_buffer(self, buffer):
        for act, obs, rew, terminated, truncated, _ in buffer.memory:
            obs = np.asarray(obs, dtype=np.float32)
            if act is None or self._prev_obs is None:
                # Episode start (or a sample whose predecessor was lost).
                self._prev_obs = obs
                continue
            self._add(self._prev_obs, act, rew, obs, terminated, truncated)
            self._prev_obs = None if (terminated or truncated) else obs

    def get_transition(self, item):
        return (
            self._obs[item],
            self._act[item],
            self._rew[item],
            self._next_obs[item],
            self._terminated[item],
            self._truncated[item],
            {},
        )

    def sample(self):
        """Vectorized batch sampling (replaces tmrl's per-item collation)."""
        idx = np.random.randint(0, self._size, size=self.batch_size)

        def to_tensor(array):
            return torch.from_numpy(array[idx]).to(self.device)

        return (
            to_tensor(self._obs),
            to_tensor(self._act),
            to_tensor(self._rew),
            to_tensor(self._next_obs),
            to_tensor(self._terminated),
            to_tensor(self._truncated),
        )


# === Roles ==========================================================================


def run_paths(run_name):
    weights = Path(cfg.WEIGHTS_FOLDER)
    checkpoints = Path(cfg.CHECKPOINTS_FOLDER)
    weights.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    return {
        "worker_model": str(weights / f"{run_name}.tmod"),
        "worker_history": str(weights / f"{run_name}_"),
        "trainer_model": str(weights / f"{run_name}_t.tmod"),
        "trainer_checkpoint": str(checkpoints / f"{run_name}_t.tcpt"),
    }


def env_factory(args):
    return partial(
        make_tmrl_env,
        forward_speed_reward_per_second=args.forward_speed_reward,
        step_seconds=args.step_seconds,
    )


def run_server(args):
    # Keep the reference: if the Server is garbage-collected, its relay shuts down.
    server = Server(
        port=args.port,
        password=cfg.PASSWORD,
        local_port=cfg.LOCAL_PORT_SERVER,
        security=cfg.SECURITY,
        keys_dir=cfg.CREDENTIALS_DIRECTORY,
    )
    print(f"tmrl server listening on port {args.port} (Ctrl+C to stop)")
    while server is not None:
        time.sleep(1.0)


def build_training_cls(args):
    memory_cls = partial(
        TransitionMemory,
        memory_size=args.memory_size,
        batch_size=args.batch_size,
    )
    agent_cls = partial(
        SpinupSacAgent,
        model_cls=MLPActorCritic,
        gamma=args.gamma,
        polyak=args.polyak,
        alpha=args.alpha,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        lr_entropy=args.lr_entropy,
        learn_entropy_coef=not args.fixed_alpha,
        target_entropy=args.target_entropy,
    )
    return partial(
        TorchTrainingOffline,
        # A (obs_space, act_space) tuple so the trainer never opens the game env.
        env_cls=(OBSERVATION_SPACE, ACTION_SPACE),
        memory_cls=memory_cls,
        training_agent_cls=agent_cls,
        epochs=args.epochs,
        rounds=args.rounds,
        steps=args.steps_per_round,
        update_model_interval=args.update_model_interval,
        update_buffer_interval=args.update_buffer_interval,
        max_training_steps_per_env_step=args.max_updates_per_env_step,
        start_training=args.start_training,
        device=args.trainer_device,
    )


def run_trainer(args):
    paths = run_paths(args.run_name)
    trainer = Trainer(
        training_cls=build_training_cls(args),
        server_ip=args.server_ip,
        server_port=args.port,
        password=cfg.PASSWORD,
        security=cfg.SECURITY,
        keys_dir=cfg.CREDENTIALS_DIRECTORY,
        model_path=paths["trainer_model"],
        checkpoint_path=paths["trainer_checkpoint"],
    )
    print(f"Trainer checkpoint: {paths['trainer_checkpoint']}")
    trainer.run()


def make_worker(args, standalone):
    paths = run_paths(args.run_name)
    return RolloutWorker(
        env_cls=env_factory(args),
        actor_module_cls=SquashedGaussianMLPActor,
        sample_compressor=drop_info,
        device=args.worker_device,
        max_samples_per_episode=args.max_episode_steps,
        model_path=paths["worker_model"],
        model_path_history=paths["worker_history"],
        model_history=args.model_history,
        standalone=standalone,
        server_ip=args.server_ip,
        server_port=args.port,
        password=cfg.PASSWORD,
        security=cfg.SECURITY,
        keys_dir=cfg.CREDENTIALS_DIRECTORY,
    )


def run_worker(args):
    worker = make_worker(args, standalone=False)
    try:
        worker.run(test_episode_interval=args.test_episode_interval)
    finally:
        worker.env.close()


def run_test(args):
    model_path = run_paths(args.run_name)["worker_model"]
    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"No trained policy at {model_path}. Train with this --run-name first."
        )
    worker = make_worker(args, standalone=True)
    try:
        worker.run_episodes(
            max_samples_per_episode=args.max_episode_steps,
            nb_episodes=args.test_episodes,
            train=False,
        )
    finally:
        worker.env.close()


def run_all(args):
    """Start the server and trainer as child processes, run the worker here."""
    script = str(Path(__file__).resolve())
    forwarded = [a for a in sys.argv[1:] if a != "--all"]
    children = []
    try:
        children.append(subprocess.Popen([sys.executable, script, "--server", *forwarded]))
        time.sleep(3.0)  # let the server bind before clients connect
        children.append(subprocess.Popen([sys.executable, script, "--trainer", *forwarded]))
        run_worker(args)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()


# === CLI ============================================================================


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Trackmania with tmrl (SAC).")
    role = parser.add_mutually_exclusive_group(required=True)
    role.add_argument("--server", action="store_true", help="run the tmrl server")
    role.add_argument("--trainer", action="store_true", help="run the SAC trainer")
    role.add_argument("--worker", action="store_true", help="drive the car and collect samples")
    role.add_argument("--all", action="store_true", help="server + trainer + worker")
    role.add_argument("--test", action="store_true", help="drive with the trained policy (no training)")

    run = parser.add_argument_group("run")
    run.add_argument("--run-name", default=DEFAULT_RUN_NAME,
                     help="names the weight/checkpoint files; change it to start fresh")
    run.add_argument("--server-ip", default="127.0.0.1")
    run.add_argument("--port", type=int, default=cfg.PORT)

    env = parser.add_argument_group("environment / worker")
    env.add_argument("--forward-speed-reward", type=float, default=1.0,
                     help="Env forward_speed_reward_per_second at the speed cap; "
                          "1.0 makes a crash cost ~2-3 s of full-speed driving "
                          "(Trainer.py still uses 0.15)")
    env.add_argument("--step-seconds", type=float, default=0.05)
    env.add_argument("--max-episode-steps", type=int, default=6000,
                     help="worker truncates episodes longer than this")
    env.add_argument("--test-episode-interval", type=int, default=0,
                     help="run a deterministic test episode every N train episodes (0 = never)")
    env.add_argument("--test-episodes", type=int, default=10, help="episodes for --test")
    env.add_argument("--model-history", type=int, default=0,
                     help="worker keeps a copy of every Nth received policy (0 = off)")
    env.add_argument("--worker-device", default="cpu")

    sac = parser.add_argument_group("SAC / training")
    sac.add_argument("--trainer-device", default=None, help="default: cuda if available")
    sac.add_argument("--epochs", type=int, default=1000)
    sac.add_argument("--rounds", type=int, default=50, help="rounds per epoch")
    sac.add_argument("--steps-per-round", type=int, default=200, help="gradient steps per round")
    sac.add_argument("--update-model-interval", type=int, default=200)
    sac.add_argument("--update-buffer-interval", type=int, default=200)
    sac.add_argument("--max-updates-per-env-step", type=float, default=1.0,
                     help="trainer waits for new samples above this update/sample ratio")
    sac.add_argument("--start-training", type=int, default=2000,
                     help="env samples required before the first update")
    sac.add_argument("--memory-size", type=int, default=1_000_000)
    sac.add_argument("--batch-size", type=int, default=256)
    sac.add_argument("--gamma", type=float, default=0.99)
    sac.add_argument("--polyak", type=float, default=0.995)
    sac.add_argument("--lr-actor", type=float, default=3e-4)
    sac.add_argument("--lr-critic", type=float, default=3e-4)
    sac.add_argument("--lr-entropy", type=float, default=3e-4)
    sac.add_argument("--alpha", type=float, default=0.2,
                     help="initial (or fixed, with --fixed-alpha) entropy coefficient")
    sac.add_argument("--fixed-alpha", action="store_true", help="do not tune alpha")
    sac.add_argument("--target-entropy", type=float, default=None,
                     help="default: -action_dim")
    return parser.parse_args(argv)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.server:
        run_server(args)
    elif args.trainer:
        run_trainer(args)
    elif args.worker:
        run_worker(args)
    elif args.all:
        run_all(args)
    else:
        run_test(args)


if __name__ == "__main__":
    # Run through the importable module so pickled trainer checkpoints refer to
    # ``tmrl_training.<Class>`` rather than ``__main__.<Class>``.
    import tmrl_training

    try:
        tmrl_training.main()
    except KeyboardInterrupt:
        pass
