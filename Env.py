import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from Server import TelemetryClient, VirtualController


class TrackmaniaEnv(gym.Env):
    """Gymnasium wrapper around Openplanet telemetry and a virtual controller."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        step_seconds=0.05,
        max_episode_seconds=300.0,
        time_penalty_per_second=0.01,
        backward_penalty_per_meter=0.05,
        backward_speed_threshold=0.5,
        stuck_speed_threshold=1.0,
        stuck_grace_seconds=5.0,
        stuck_respawn_seconds=10.0,
        backward_respawn_seconds=3.0,
        stuck_penalty_per_second=0.2,
        respawn_penalty=1.0,
        finish_bonus=10.0,
        forward_speed_reward_per_second=0.02,
        forward_speed_reward_speed_cap=50.0,
    ):
        super().__init__()

        if step_seconds <= 0:
            raise ValueError("step_seconds must be greater than zero")
        if max_episode_seconds <= 0:
            raise ValueError("max_episode_seconds must be greater than zero")
        if backward_penalty_per_meter < 0:
            raise ValueError("backward_penalty_per_meter must not be negative")
        if backward_speed_threshold < 0:
            raise ValueError("backward_speed_threshold must not be negative")
        if stuck_speed_threshold < 0 or stuck_grace_seconds < 0:
            raise ValueError("stuck speed threshold and grace period must not be negative")
        if stuck_penalty_per_second < 0:
            raise ValueError("stuck_penalty_per_second must not be negative")
        if stuck_respawn_seconds <= stuck_grace_seconds:
            raise ValueError("stuck_respawn_seconds must exceed stuck_grace_seconds")
        if backward_respawn_seconds <= 0:
            raise ValueError("backward_respawn_seconds must be greater than zero")
        if forward_speed_reward_per_second < 0:
            raise ValueError("forward_speed_reward_per_second must not be negative")
        if forward_speed_reward_speed_cap <= 0:
            raise ValueError("forward_speed_reward_speed_cap must be greater than zero")

        self.step_seconds = step_seconds
        self.max_episode_seconds = max_episode_seconds
        self.time_penalty_per_second = time_penalty_per_second
        self.backward_penalty_per_meter = backward_penalty_per_meter
        self.backward_speed_threshold = backward_speed_threshold
        self.stuck_speed_threshold = stuck_speed_threshold
        self.stuck_grace_seconds = stuck_grace_seconds
        self.stuck_respawn_seconds = stuck_respawn_seconds
        self.backward_respawn_seconds = backward_respawn_seconds
        self.stuck_penalty_per_second = stuck_penalty_per_second
        self.respawn_penalty = respawn_penalty
        self.finish_bonus = finish_bonus
        self.forward_speed_reward_per_second = forward_speed_reward_per_second
        self.forward_speed_reward_speed_cap = forward_speed_reward_speed_cap

        # Action: steering in [-1, 1], forward throttle in [0, 1].
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Fixed-size, normalized observation vector.
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(16,),
            dtype=np.float32,
        )

        self.telemetry = TelemetryClient()
        self.controller = VirtualController()

        self._ready = False
        self._closed = False
        self._previous_frame = None
        self._episode_start = None
        self._previous_cp_count = 0
        self._previous_respawns = 0
        self._stationary_seconds = 0.0
        self._backward_seconds = 0.0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if self._closed:
            raise RuntimeError("Cannot reset a closed TrackmaniaEnv")

        self.controller.release_all()

        if not self._ready:
            self.telemetry.wait_until_ready()
            self._ready = True

        # This resets the RL episode's counters, not the Trackmania race.
        # Start or restart the race in-game before calling reset().
        frame = self.telemetry.get_latest(timeout=10.0)

        self._previous_frame = frame
        self._previous_cp_count = self._checkpoint_count(frame)
        self._previous_respawns = self._respawn_count(frame)
        self._episode_start = time.monotonic()
        self._stationary_seconds = 0.0
        self._backward_seconds = 0.0

        observation = self._observation(frame)
        info = {
            "checkpoint_count": self._previous_cp_count,
            "respawns": self._previous_respawns,
            "game_reset": False,
        }
        return observation, info

    def step(self, action):
        if self._closed:
            raise RuntimeError("Cannot step a closed TrackmaniaEnv")
        if self._previous_frame is None:
            raise RuntimeError("Call reset() before step()")

        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError(
                "Action must be a finite [steering, throttle] vector with "
                f"steering in [-1, 1] and throttle in [0, 1]; got {action}"
            )

        steer = float(action[0])
        gas = float(action[1])

        step_start = time.monotonic()
        self.controller.drive(gas=gas, brake=0.0, steer=steer)
        time.sleep(self.step_seconds)

        frame = self.telemetry.get_latest(timeout=10.0)
        elapsed = time.monotonic() - step_start

        cp_count = self._checkpoint_count(frame)
        respawns = self._respawn_count(frame)
        forward_speed = self._forward_speed(frame)
        forward_speed_fraction = np.clip(
            forward_speed / self.forward_speed_reward_speed_cap, 0.0, 1.0
        )
        forward_speed_reward = (
            self.forward_speed_reward_per_second
            * float(forward_speed_fraction)
            * elapsed
        )
        backward_speed = max(
            0.0, -forward_speed - self.backward_speed_threshold
        )
        backward_penalty = (
            self.backward_penalty_per_meter * backward_speed * elapsed
        )
        self._backward_seconds = (
            self._backward_seconds + elapsed if backward_speed > 0.0 else 0.0
        )
        finished = self._is_finished(frame)
        stuck_penalty = self._stuck_penalty(
            frame.get("spd", 0.0), elapsed, finished
        )
        stuck_seconds = self._stationary_seconds
        backward_seconds = self._backward_seconds
        auto_respawned = (
            not finished
            and (
                stuck_seconds >= self.stuck_respawn_seconds
                or backward_seconds >= self.backward_respawn_seconds
            )
        )
        if auto_respawned:
            self.controller.respawn()
            self._stationary_seconds = 0.0
            self._backward_seconds = 0.0

        # Reward progress and forward speed; penalize time, reverse motion, and respawns.
        checkpoints_gained = max(0, cp_count - self._previous_cp_count)
        respawns_added = max(0, respawns - self._previous_respawns)
        reward = (
            float(checkpoints_gained)
            + forward_speed_reward
            - self.time_penalty_per_second * elapsed
            - backward_penalty
            - stuck_penalty
            - self.respawn_penalty * respawns_added
        )

        if finished and not self._is_finished(self._previous_frame):
            reward += self.finish_bonus

        self._previous_frame = frame
        self._previous_cp_count = cp_count
        self._previous_respawns = respawns

        terminated = finished
        truncated = (
            time.monotonic() - self._episode_start >= self.max_episode_seconds
        )

        if terminated or truncated:
            self.controller.release_all()

        info = {
            "checkpoint_count": cp_count,
            "checkpoints_gained": checkpoints_gained,
            "respawns": respawns,
            "respawns_added": respawns_added,
            "forward_speed": forward_speed,
            "forward_speed_reward": forward_speed_reward,
            "backward_penalty": backward_penalty,
            "backward_seconds": backward_seconds,
            "stuck_seconds": stuck_seconds,
            "stuck_penalty": stuck_penalty,
            "auto_respawned": auto_respawned,
            "finished": finished,
        }

        return self._observation(frame), float(reward), terminated, truncated, info

    @staticmethod
    def _checkpoint_count(frame):
        return int(frame.get("cp.localPlayer.cpCount", 0.0))

    @staticmethod
    def _respawn_count(frame):
        return int(frame.get("cp.localPlayer.nbRespawnsRequested", 0.0))

    @staticmethod
    def _is_finished(frame):
        return bool(
            frame.get("finished", 0.0)
            or frame.get("cp.localPlayer.isFinished", 0.0)
        )

    @staticmethod
    def _forward_speed(frame):
        return sum(
            frame.get(f"worldVel.{axis}", 0.0)
            * frame.get(f"dir.{axis}", 0.0)
            for axis in "xyz"
        )

    def _stuck_penalty(self, speed, elapsed, finished):
        if finished or speed >= self.stuck_speed_threshold:
            self._stationary_seconds = 0.0
            return 0.0

        previous_stationary_seconds = self._stationary_seconds
        self._stationary_seconds += elapsed
        penalized_seconds = max(
            0.0, self._stationary_seconds - self.stuck_grace_seconds
        ) - max(0.0, previous_stationary_seconds - self.stuck_grace_seconds)
        return self.stuck_penalty_per_second * penalized_seconds

    @staticmethod
    def _observation(frame):
        cp_count = frame.get("cp.localPlayer.cpCount", 0.0)
        cps_to_finish = max(
            frame.get("cp.cpsToFinish", frame.get("race.cpsToFinish", 1.0)),
            1.0,
        )

        values = np.array(
            [
                frame.get("spd", 0.0) / 100.0,
                frame.get("frontSpeed", 0.0) / 100.0,
                frame.get("accel", 0.0) / 30.0,
                frame.get("worldVel.x", 0.0) / 100.0,
                frame.get("worldVel.y", 0.0) / 100.0,
                frame.get("worldVel.z", 0.0) / 100.0,
                frame.get("dir.x", 0.0),
                frame.get("dir.y", 0.0),
                frame.get("dir.z", 0.0),
                frame.get("steer", 0.0),
                frame.get("throttle", 0.0),
                frame.get("brake", 0.0),
                frame.get("groundContact", 0.0),
                cp_count / cps_to_finish,
                frame.get("cp.localPlayer.currentRaceTime", 0.0) / 300_000.0,
                frame.get("cp.localPlayer.nbRespawnsRequested", 0.0) / 10.0,
            ],
            dtype=np.float32,
        )

        return np.clip(values, -1.0, 1.0).astype(np.float32)

    def close(self):
        if self._closed:
            return

        self._closed = True
        try:
            self.controller.close()
        finally:
            self.telemetry.close()


def make_env(**kwargs):
    return TrackmaniaEnv(**kwargs)