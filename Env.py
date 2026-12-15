import ctypes
import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from Server import TelemetryClient, VirtualController


class TrackmaniaEnv(gym.Env):
    """Gymnasium wrapper around Openplanet telemetry and a virtual controller."""

    metadata = {"render_modes": []}
    reward_gate_x_min = 1180.0
    reward_gate_x_max = 1220.0
    reward_gate_z = 1330.0
    second_reward_gate_z = 1265.0
    third_reward_gate_x = 1080.0
    third_reward_gate_z_min = 1180.0
    third_reward_gate_z_max = 1220.0
    kill_box_regions = (
        (1209.0, 1209.0, 1200.0, 1350.0),
        (1060.0, 1150.0, 1211.0, 1215.0),
        (1185.0, 1190.0, 1260.0, 1350.0),
        (801.0, 803.0, 1475.0, 1532.0),
        (829.0, 831.0, 1475.0, 1534.0),
    )
    additional_reward_gates = (
        ((1043.0, 1234.0), (1027.0, 1220.0)),
        ((1010.0, 1250.0), (990.0, 1250.0)),
        ((1010.0, 1255.0), (990.0, 1255.0)),
        ((1010.0, 1260.0), (990.0, 1260.0)),
        ((1010.0, 1265.0), (990.0, 1265.0)),
        ((1010.0, 1270.0), (990.0, 1270.0)),
        ((1010.0, 1275.0), (990.0, 1275.0)),
        ((1010.0, 1280.0), (990.0, 1280.0)),
        ((1010.0, 1285.0), (990.0, 1285.0)),
        ((1010.0, 1290.0), (990.0, 1290.0)),
        ((992.0, 1362.0), (1012.0, 1371.0)),
        ((960.0, 1402.0), (960.0, 1381.0)),
        ((908.0, 1402.0), (908.0, 1381.0)),
        ((839.0, 1434.0), (820.0, 1420.0)),
        ((851.0, 1593.0), (831.0, 1605.0)),
        ((828.0, 1727.0), (846.0, 1742.0)),
        ((601.0, 1720.0), (620.0, 1732.0)),
        ((604.0, 1630.0), (581.0, 1623.0)),
        ((631.0, 1583.0), (610.0, 1586.0)),
        ((698.0, 1508.0), (670.0, 1504.0)),
        ((805.0, 1503.0), (829.0, 1506.0)),
        ((747.0, 1786.0), (745.0, 1765.0)),
        ((827.0, 1597.0), (844.0, 1583.0)),
    )
    reward_gate_value = 0.5
    manual_respawn_virtual_key = 0x77
    respawn_telemetry_timeout_seconds = 10.0
    respawn_settle_seconds = 0.5

    def __init__(
        self,
        step_seconds=0.05,
        max_episode_seconds=300.0,
        race_restart_timeout_seconds=300.0,
        time_penalty_per_second=0.01,
        backward_penalty_per_meter=0.05,
        backward_speed_threshold=0.5,
        stuck_speed_threshold=1.0,
        stuck_grace_seconds=5.0,
        stuck_respawn_seconds=10.0,
        backward_respawn_seconds=3.0,
        stuck_penalty_per_second=0.2,
        zero_speed_penalty_per_second=5.0,
        respawn_penalty=1.0,
        manual_respawn_extra_penalty=4.0,
        finish_bonus=10.0,
        forward_speed_reward_per_second=0.0,
        forward_speed_reward_speed_cap=50.0,
        wall_penalty=1.0,
        wall_speed_drop_threshold=5.0,
        wall_cooldown_seconds=0.25,
        wall_penalty_per_meter_per_second=0.02,
        terminate_on_wall=True,
        respawn_on_wall=True,
        checkpoint_time_targets=None,
        checkpoint_speed_bonus=0.5,
        reward_gate_early_bonus=0.5,
        reward_gate_early_window_seconds=60.0,
        initial_gate_timeout_seconds=15.0,
        gate_progress_timeout_seconds=15.0,
        grind_speed_threshold=5.0,
        grind_throttle_threshold=0.5,
        grind_min_acceleration=2.0,
        grind_grace_seconds=0.5,
        grind_penalty_per_second=1.0,
        reward_gate_progress_per_meter=0.005,
    ):
        super().__init__()

        if step_seconds <= 0:
            raise ValueError("step_seconds must be greater than zero")
        if max_episode_seconds <= 0:
            raise ValueError("max_episode_seconds must be greater than zero")
        if race_restart_timeout_seconds <= 0:
            raise ValueError("race_restart_timeout_seconds must be greater than zero")
        if backward_penalty_per_meter < 0:
            raise ValueError("backward_penalty_per_meter must not be negative")
        if backward_speed_threshold < 0:
            raise ValueError("backward_speed_threshold must not be negative")
        if stuck_speed_threshold < 0 or stuck_grace_seconds < 0:
            raise ValueError("stuck speed threshold and grace period must not be negative")
        if stuck_penalty_per_second < 0:
            raise ValueError("stuck_penalty_per_second must not be negative")
        if zero_speed_penalty_per_second < 0:
            raise ValueError("zero_speed_penalty_per_second must not be negative")
        if manual_respawn_extra_penalty < 0:
            raise ValueError(
                "manual_respawn_extra_penalty must not be negative"
            )
        if stuck_respawn_seconds <= stuck_grace_seconds:
            raise ValueError("stuck_respawn_seconds must exceed stuck_grace_seconds")
        if backward_respawn_seconds <= 0:
            raise ValueError("backward_respawn_seconds must be greater than zero")
        if forward_speed_reward_per_second < 0:
            raise ValueError("forward_speed_reward_per_second must not be negative")
        if forward_speed_reward_speed_cap <= 0:
            raise ValueError("forward_speed_reward_speed_cap must be greater than zero")
        if wall_penalty < 0:
            raise ValueError("wall_penalty must not be negative")
        if wall_speed_drop_threshold < 0:
            raise ValueError("wall_speed_drop_threshold must not be negative")
        if wall_cooldown_seconds < 0:
            raise ValueError("wall_cooldown_seconds must not be negative")
        if wall_penalty_per_meter_per_second < 0:
            raise ValueError("wall_penalty_per_meter_per_second must not be negative")

        self.step_seconds = step_seconds
        self.max_episode_seconds = max_episode_seconds
        self.race_restart_timeout_seconds = race_restart_timeout_seconds
        self.time_penalty_per_second = time_penalty_per_second
        self.backward_penalty_per_meter = backward_penalty_per_meter
        self.backward_speed_threshold = backward_speed_threshold
        self.stuck_speed_threshold = stuck_speed_threshold
        self.stuck_grace_seconds = stuck_grace_seconds
        self.stuck_respawn_seconds = stuck_respawn_seconds
        self.backward_respawn_seconds = backward_respawn_seconds
        self.stuck_penalty_per_second = stuck_penalty_per_second
        self.zero_speed_penalty_per_second = zero_speed_penalty_per_second
        self.respawn_penalty = respawn_penalty
        self.manual_respawn_extra_penalty = manual_respawn_extra_penalty
        self.finish_bonus = finish_bonus
        self.forward_speed_reward_per_second = forward_speed_reward_per_second
        self.forward_speed_reward_speed_cap = forward_speed_reward_speed_cap
        self.wall_penalty = wall_penalty
        self.wall_speed_drop_threshold = wall_speed_drop_threshold
        self.wall_cooldown_seconds = wall_cooldown_seconds
        self.wall_penalty_per_meter_per_second = wall_penalty_per_meter_per_second
        self.terminate_on_wall = terminate_on_wall
        self.respawn_on_wall = respawn_on_wall
        self.checkpoint_time_targets = checkpoint_time_targets or {}
        self.checkpoint_speed_bonus = checkpoint_speed_bonus
        self.reward_gate_early_bonus = reward_gate_early_bonus
        self.reward_gate_early_window_seconds = reward_gate_early_window_seconds
        self.initial_gate_timeout_seconds = initial_gate_timeout_seconds
        self.reward_gate_progress_per_meter = reward_gate_progress_per_meter
        # After the first gate, respawn if no new gate or checkpoint is reached
        # within this many seconds of race time (stops wall-hugging episodes).
        self.gate_progress_timeout_seconds = gate_progress_timeout_seconds
        # "Grinding": throttle held, car slow, and not speeding up (e.g. scraping
        # along a wall). Penalized per second after a short grace period.
        self.grind_speed_threshold = grind_speed_threshold
        self.grind_throttle_threshold = grind_throttle_threshold
        self.grind_min_acceleration = grind_min_acceleration
        self.grind_grace_seconds = grind_grace_seconds
        self.grind_penalty_per_second = grind_penalty_per_second

        if gate_progress_timeout_seconds <= 0:
            raise ValueError("gate_progress_timeout_seconds must be greater than zero")
        if grind_speed_threshold < 0 or grind_grace_seconds < 0:
            raise ValueError("grind speed threshold and grace period must not be negative")
        if grind_penalty_per_second < 0:
            raise ValueError("grind_penalty_per_second must not be negative")

        if checkpoint_speed_bonus < 0:
            raise ValueError("checkpoint_speed_bonus must not be negative")
        if any(target <= 0 for target in self.checkpoint_time_targets.values()):
            raise ValueError("checkpoint target times must be greater than zero")
        if reward_gate_early_bonus < 0:
            raise ValueError("reward_gate_early_bonus must not be negative")
        if reward_gate_early_window_seconds <= 0:
            raise ValueError(
                "reward_gate_early_window_seconds must be greater than zero"
            )
        if initial_gate_timeout_seconds <= 0:
            raise ValueError(
                "initial_gate_timeout_seconds must be greater than zero"
            )
        if reward_gate_progress_per_meter < 0:
            raise ValueError("reward_gate_progress_per_meter must not be negative")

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
            shape=(21,),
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
        self._grind_seconds = 0.0
        self._wall_cooldown = 0.0
        self._position_origin = None
        self._reward_gate_claimed = False
        self._second_reward_gate_claimed = False
        self._third_reward_gate_claimed = False
        self._additional_reward_gates_claimed = [
            False
        ] * len(self.additional_reward_gates)
        self._gate_race_start_time = None
        self._gate_attempt_start_time_ms = None
        self._gate_attempt_closest_distance = None
        self._manual_respawn_was_down = False
        self._episode_ended = False
        self._episode_race_start_time = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if self._closed:
            raise RuntimeError("Cannot reset a closed TrackmaniaEnv")

        self.controller.release_all()

        if not self._ready:
            self.telemetry.wait_until_ready()
            self._ready = True

        if self._episode_ended:
            self.controller.respawn()
            frame = self._wait_for_respawn()
        else:
            frame = self.telemetry.get_latest(timeout=10.0)

        self._sync_reward_gate_race(frame)
        self._episode_race_start_time = frame.get("cp.localPlayer.startTime")
        self._episode_ended = False
        self._previous_frame = frame
        self._previous_cp_count = self._checkpoint_count(frame)
        self._previous_respawns = self._respawn_count(frame)
        self._episode_start = time.monotonic()
        self._stationary_seconds = 0.0
        self._backward_seconds = 0.0
        self._grind_seconds = 0.0
        self._wall_cooldown = 0.0
        self._position_origin = self._position(frame)

        observation = self._observation(
            frame,
            self._position_origin,
            self._reward_gate_target_offset(frame),
        )
        info = {
            "checkpoint_count": self._previous_cp_count,
            "respawns": self._previous_respawns,
            "game_reset": False,
        }
        return observation, info

    def respawn_at_checkpoint(self):
        if self._closed:
            raise RuntimeError("Cannot respawn in a closed TrackmaniaEnv")
        if self._previous_frame is None:
            raise RuntimeError("Call reset() before respawn_at_checkpoint()")

        self._episode_ended = True
        return self.reset()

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
        progress_gate = self._nearest_unclaimed_reward_gate(
            self._previous_frame
        )

        manual_respawn_requested = self._manual_respawn_requested(
            self._manual_respawn_key_is_down()
        )
        checkpoint_status_reported = False
        if manual_respawn_requested:
            if not self._reward_gate_claimed:
                self._report_reward_gate_status(
                    "manual respawn",
                    self._distance_to_reward_gate(self._previous_frame),
                )
                checkpoint_status_reported = True
            self.controller.respawn()
            self._stationary_seconds = 0.0
            self._backward_seconds = 0.0
            self._restart_gate_attempt(self._previous_frame)

        step_start = time.monotonic()
        self.controller.drive(gas=gas, brake=0.0, steer=steer)
        time.sleep(self.step_seconds)

        frame = self.telemetry.get_latest(timeout=10.0)
        elapsed = time.monotonic() - step_start

        cp_count = self._checkpoint_count(frame)
        respawns = self._respawn_count(frame)
        respawns_added = max(0, respawns - self._previous_respawns)
        race_changed = self._sync_reward_gate_race(frame)
        kill_box_triggered = (
            not race_changed
            and not manual_respawn_requested
            and any(
                self._enters_kill_box(
                    self._previous_frame, frame, region
                )
                for region in self.kill_box_regions
            )
        )
        if kill_box_triggered:
            self.controller.respawn()
            self._stationary_seconds = 0.0
            self._backward_seconds = 0.0
            self._restart_gate_attempt(frame)
        first_gate_crossed = (
            not race_changed
            and not self._reward_gate_claimed
            and self._crosses_reward_gate(self._previous_frame, frame)
        )
        second_gate_crossed = (
            not race_changed
            and not self._second_reward_gate_claimed
            and self._crosses_second_reward_gate(self._previous_frame, frame)
        )
        third_gate_crossed = (
            not race_changed
            and not self._third_reward_gate_claimed
            and self._crosses_third_reward_gate(self._previous_frame, frame)
        )
        additional_gates_crossed = [
            not race_changed
            and not claimed
            and self._crosses_reward_gate_segment(
                self._previous_frame, frame, gate
            )
            for claimed, gate in zip(
                self._additional_reward_gates_claimed,
                self.additional_reward_gates,
            )
        ]
        checkpoint_distance = self._distance_to_reward_gate(frame)
        if not self._reward_gate_claimed and checkpoint_distance is not None:
            if self._gate_attempt_closest_distance is None:
                self._gate_attempt_closest_distance = checkpoint_distance
            else:
                self._gate_attempt_closest_distance = min(
                    self._gate_attempt_closest_distance,
                    checkpoint_distance,
                )
        forward_speed = self._forward_speed(frame)
        previous_forward_speed = self._forward_speed(self._previous_frame)
        speed_drop = max(
            0.0,
            float(self._previous_frame.get("spd", 0.0))
            - float(frame.get("spd", 0.0)),
        )
        forward_speed_drop = max(
            0.0, previous_forward_speed - forward_speed
        )
        wall_collision = (
            self._wall_cooldown <= 0.0
            and speed_drop >= self.wall_speed_drop_threshold
            and forward_speed_drop >= self.wall_speed_drop_threshold * 0.5
        )
        if wall_collision:
            if not self._reward_gate_claimed and not checkpoint_status_reported:
                self._report_reward_gate_status("wall collision", checkpoint_distance)
                checkpoint_status_reported = True
            wall_impact_penalty = (
                self.wall_penalty
                + self.wall_penalty_per_meter_per_second * speed_drop
            )
            self._wall_cooldown = self.wall_cooldown_seconds
            if self.respawn_on_wall and not kill_box_triggered:
                self.controller.respawn()
                if self.terminate_on_wall:
                    wall_impact_penalty += self.respawn_penalty
                self._stationary_seconds = 0.0
                self._backward_seconds = 0.0
                self._restart_gate_attempt(frame)
        else:
            wall_impact_penalty = 0.0
        self._wall_cooldown = max(
            0.0, self._wall_cooldown - elapsed
        )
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
        previous_stationary_seconds = self._stationary_seconds
        stuck_penalty = self._stuck_penalty(
            frame.get("spd", 0.0), elapsed, finished
        )
        zero_speed_penalty = self._zero_speed_penalty(
            frame.get("spd"),
            elapsed,
            finished,
            previous_stationary_seconds,
        )
        grind_penalty = self._grind_penalty(
            gas, self._previous_frame, frame, elapsed, finished
        )
        stuck_seconds = self._stationary_seconds
        backward_seconds = self._backward_seconds
        auto_respawned = (
            not finished
            and not kill_box_triggered
            and (
                stuck_seconds >= self.stuck_respawn_seconds
                or backward_seconds >= self.backward_respawn_seconds
            )
        )
        if auto_respawned:
            if not self._reward_gate_claimed and not checkpoint_status_reported:
                self._report_reward_gate_status("automatic respawn", checkpoint_distance)
                checkpoint_status_reported = True
            self.controller.respawn()
            self._stationary_seconds = 0.0
            self._backward_seconds = 0.0
            self._restart_gate_attempt(frame)

        any_gate_crossed = (
            first_gate_crossed
            or second_gate_crossed
            or third_gate_crossed
            or any(additional_gates_crossed)
        )
        initial_gate_timeout_respawned = (
            not any_gate_crossed
            and cp_count <= self._previous_cp_count
            and not kill_box_triggered
            and not wall_collision
            and not auto_respawned
            and self._initial_gate_timeout_due(frame)
        )
        if initial_gate_timeout_respawned:
            if not self._reward_gate_claimed and not checkpoint_status_reported:
                self._report_reward_gate_status(
                    "gate timeout",
                    checkpoint_distance,
                )
                checkpoint_status_reported = True
            elif self._reward_gate_claimed:
                print(
                    "No new reward gate within "
                    f"{self.gate_progress_timeout_seconds:.0f}s; respawning."
                )
            self.controller.respawn()
            self._stationary_seconds = 0.0
            self._backward_seconds = 0.0
            self._restart_gate_attempt(frame)

        reward_gate_progress = 0.0
        if (
            progress_gate is not None
            and not race_changed
            and not wall_collision
            and respawns_added == 0
            and not manual_respawn_requested
            and not kill_box_triggered
            and not auto_respawned
            and not initial_gate_timeout_respawned
        ):
            previous_distance = self._distance_to_gate_segment(
                self._previous_frame, progress_gate[1]
            )
            current_distance = self._distance_to_gate_segment(
                frame, progress_gate[1]
            )
            reward_gate_progress = self.reward_gate_progress_per_meter * (
                previous_distance - current_distance
            )

        # Reward progress and forward speed; penalize time, reverse motion, and respawns.
        checkpoints_gained = max(0, cp_count - self._previous_cp_count)
        manual_respawn_penalty = (
            self.manual_respawn_extra_penalty
            if manual_respawn_requested
            else 0.0
        )
        kill_box_penalty = (
            self.manual_respawn_extra_penalty if kill_box_triggered else 0.0
        )
        checkpoint_speed_bonus = 0.0
        checkpoint_times = frame.get("lists", {}).get(
            "cp.localPlayer.cpTimes", []
        )

        if not wall_collision and respawns_added == 0:
            for cp_index in range(self._previous_cp_count, cp_count):
                target_seconds = self.checkpoint_time_targets.get(cp_index)
                if target_seconds is None or cp_index >= len(checkpoint_times):
                    continue

                previous_time_ms = checkpoint_times[cp_index - 1] if cp_index else 0
                split_seconds = (
                    checkpoint_times[cp_index] - previous_time_ms
                ) / 1000.0
                improvement = np.clip(
                    (target_seconds - split_seconds) / target_seconds,
                    0.0,
                    1.0,
                )
                checkpoint_speed_bonus += self.checkpoint_speed_bonus * float(improvement)
        reward_gate_bonus = 0.0
        reward_gate_time_bonus = 0.0
        if (
            not race_changed
            and not wall_collision
            and respawns_added == 0
        ):
            gate_time_bonus = self._reward_gate_time_bonus(
                frame.get("cp.localPlayer.currentRaceTime")
            )
            if first_gate_crossed:
                reward_gate_time_bonus += gate_time_bonus
                reward_gate_bonus += self.reward_gate_value + gate_time_bonus
                self._reward_gate_claimed = True
            if second_gate_crossed:
                reward_gate_time_bonus += gate_time_bonus
                reward_gate_bonus += self.reward_gate_value + gate_time_bonus
                self._second_reward_gate_claimed = True
            if third_gate_crossed:
                reward_gate_time_bonus += gate_time_bonus
                reward_gate_bonus += self.reward_gate_value + gate_time_bonus
                self._third_reward_gate_claimed = True
            for index, gate_crossed in enumerate(additional_gates_crossed):
                if gate_crossed:
                    reward_gate_time_bonus += gate_time_bonus
                    reward_gate_bonus += self.reward_gate_value + gate_time_bonus
                    self._additional_reward_gates_claimed[index] = True
        if reward_gate_bonus:
            print("Reward checkpoint crossed.")

        if checkpoints_gained:
            print(f"TrackMania checkpoint crossed (count: {cp_count}).")

        if reward_gate_bonus or checkpoints_gained:
            # Progress made: restart the no-progress timeout from now.
            race_time_ms = frame.get("cp.localPlayer.currentRaceTime")
            if race_time_ms is not None:
                self._gate_attempt_start_time_ms = float(race_time_ms)

        reward = (
            float(checkpoints_gained)
            + reward_gate_bonus
            + reward_gate_progress
            + forward_speed_reward
            - self.time_penalty_per_second * elapsed
            - backward_penalty
            - stuck_penalty
            - zero_speed_penalty
            - grind_penalty
            - self.respawn_penalty * respawns_added
            - manual_respawn_penalty
            - kill_box_penalty
            - wall_impact_penalty
        )

        if finished and not self._is_finished(self._previous_frame):
            reward += self.finish_bonus

        self._previous_frame = frame
        self._previous_cp_count = cp_count
        self._previous_respawns = respawns

        terminated = bool(finished or (wall_collision and self.terminate_on_wall))
        truncated = (
            time.monotonic() - self._episode_start >= self.max_episode_seconds
        )

        if terminated or truncated:
            self.controller.release_all()
            self._episode_ended = True
            if not self._reward_gate_claimed and not checkpoint_status_reported:
                reason = "episode ended"
                if terminated:
                    reason = "episode terminated"
                elif truncated:
                    reason = "episode time limit"
                self._report_reward_gate_status(reason, checkpoint_distance)

        info = {
            "checkpoint_count": cp_count,
            "checkpoints_gained": checkpoints_gained,
            "reward_checkpoint_crossed": (
                self._reward_gate_claimed
                or self._second_reward_gate_claimed
                or self._third_reward_gate_claimed
                or any(self._additional_reward_gates_claimed)
            ),
            "reward_gate_2_crossed": self._second_reward_gate_claimed,
            "reward_gate_3_crossed": self._third_reward_gate_claimed,
            **{
                f"reward_gate_{index + 4}_crossed": claimed
                for index, claimed in enumerate(
                    self._additional_reward_gates_claimed
                )
            },
            "reward_checkpoint_distance": checkpoint_distance,
            "reward_checkpoint_closest_distance": (
                self._gate_attempt_closest_distance
            ),
            "respawns": respawns,
            "respawns_added": respawns_added,
            "manual_respawn_requested": manual_respawn_requested,
            "manual_respawn_penalty": manual_respawn_penalty,
            "kill_box_triggered": kill_box_triggered,
            "kill_box_penalty": kill_box_penalty,
            "initial_gate_timeout_respawned": initial_gate_timeout_respawned,
            "forward_speed": forward_speed,
            "forward_speed_reward": forward_speed_reward,
            "backward_penalty": backward_penalty,
            "backward_seconds": backward_seconds,
            "stuck_seconds": stuck_seconds,
            "stuck_penalty": stuck_penalty,
            "zero_speed_penalty": zero_speed_penalty,
            "grind_seconds": self._grind_seconds,
            "grind_penalty": grind_penalty,
            "auto_respawned": auto_respawned,
            "wall_collision": wall_collision,
            "wall_speed_drop": speed_drop,
            "wall_impact_penalty": wall_impact_penalty,
            "reward_gate_bonus": reward_gate_bonus,
            "reward_gate_progress": reward_gate_progress,
            "reward_gate_time_bonus": reward_gate_time_bonus,
            "finished": finished,
        }

        return (
            self._observation(
                frame,
                self._position_origin,
                self._reward_gate_target_offset(frame),
            ),
            float(reward),
            terminated,
            truncated,
            info,
        )

    @staticmethod
    def _checkpoint_count(frame):
        return int(frame.get("cp.localPlayer.cpCount", 0.0))

    @staticmethod
    def _respawn_count(frame):
        return int(
            frame.get(
                "cp.localPlayer.nbRespawnsRequested",
                frame.get("cp.localPlayer.spawnCount", 0.0),
            )
        )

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

    @staticmethod
    def _position(frame):
        return np.array(
            [frame.get(f"pos.{axis}", 0.0) for axis in "xyz"],
            dtype=np.float32,
        )

    def _sync_reward_gate_race(self, frame):
        race_start_time = frame.get("cp.localPlayer.startTime")
        if race_start_time is None:
            return False
        if race_start_time != self._gate_race_start_time:
            self._gate_race_start_time = race_start_time
            self._reward_gate_claimed = False
            self._second_reward_gate_claimed = False
            self._third_reward_gate_claimed = False
            self._additional_reward_gates_claimed = [
                False
            ] * len(self.additional_reward_gates)
            self._restart_gate_attempt(frame)
            return True
        if self._gate_attempt_start_time_ms is None:
            self._restart_gate_attempt(frame)
        return False

    def _restart_gate_attempt(self, frame):
        self._grind_seconds = 0.0
        race_time_ms = frame.get("cp.localPlayer.currentRaceTime")
        if race_time_ms is not None:
            self._gate_attempt_start_time_ms = float(race_time_ms)
        self._gate_attempt_closest_distance = self._distance_to_reward_gate(frame)

    @classmethod
    def _distance_to_reward_gate(cls, frame):
        x = frame.get("pos.x")
        z = frame.get("pos.z")
        if x is None or z is None:
            return None

        x = float(x)
        z = float(z)
        nearest_x = float(np.clip(x, cls.reward_gate_x_min, cls.reward_gate_x_max))
        return float(np.hypot(x - nearest_x, z - cls.reward_gate_z))

    def _reward_gate_segments(self):
        return (
            (
                (self.reward_gate_x_min, self.reward_gate_z),
                (self.reward_gate_x_max, self.reward_gate_z),
            ),
            (
                (self.reward_gate_x_min, self.second_reward_gate_z),
                (self.reward_gate_x_max, self.second_reward_gate_z),
            ),
            (
                (self.third_reward_gate_x, self.third_reward_gate_z_min),
                (self.third_reward_gate_x, self.third_reward_gate_z_max),
            ),
            *self.additional_reward_gates,
        )

    def _reward_gate_claims(self):
        return (
            self._reward_gate_claimed,
            self._second_reward_gate_claimed,
            self._third_reward_gate_claimed,
            *self._additional_reward_gates_claimed,
        )

    def _nearest_unclaimed_reward_gate(self, frame):
        if frame.get("pos.x") is None or frame.get("pos.z") is None:
            return None

        gates = self._reward_gate_segments()
        claims = self._reward_gate_claims()
        unclaimed = (
            (index, gate)
            for index, (gate, claimed) in enumerate(zip(gates, claims))
            if not claimed
        )
        return min(
            unclaimed,
            key=lambda item: self._distance_to_gate_segment(frame, item[1]),
            default=None,
        )

    @staticmethod
    def _closest_point_on_gate(frame, gate):
        x = frame.get("pos.x")
        z = frame.get("pos.z")
        if x is None or z is None:
            return None

        start = np.asarray(gate[0], dtype=np.float64)
        end = np.asarray(gate[1], dtype=np.float64)
        position = np.asarray((x, z), dtype=np.float64)
        segment = end - start
        segment_length_squared = float(np.dot(segment, segment))
        if segment_length_squared == 0.0:
            return start
        fraction = np.clip(
            np.dot(position - start, segment) / segment_length_squared,
            0.0,
            1.0,
        )
        return start + fraction * segment

    @classmethod
    def _distance_to_gate_segment(cls, frame, gate):
        closest_point = cls._closest_point_on_gate(frame, gate)
        if closest_point is None:
            return 0.0
        position = np.asarray(
            (float(frame["pos.x"]), float(frame["pos.z"])),
            dtype=np.float64,
        )
        return float(np.linalg.norm(position - closest_point))

    def _reward_gate_target_offset(self, frame):
        target = self._nearest_unclaimed_reward_gate(frame)
        if target is None:
            return (0.0, 0.0)
        closest_point = self._closest_point_on_gate(frame, target[1])
        if closest_point is None:
            return (0.0, 0.0)
        position = np.asarray(
            (float(frame["pos.x"]), float(frame["pos.z"])),
            dtype=np.float64,
        )
        return tuple(np.clip((closest_point - position) / 1000.0, -1.0, 1.0))

    def _report_reward_gate_status(self, reason, current_distance):
        closest_distance = self._gate_attempt_closest_distance
        if closest_distance is None:
            closest_distance = current_distance
        if closest_distance is None:
            print(
                f"Reward checkpoint not crossed before {reason}; "
                "distance unavailable because position telemetry is missing."
            )
            return

        print(
            f"Reward checkpoint not crossed before {reason}; "
            f"closest observed distance was {closest_distance:.1f} m."
        )

    def _wait_for_respawn(self):
        deadline = time.monotonic() + self.respawn_telemetry_timeout_seconds
        frame = None
        while frame is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    "Timed out waiting for telemetry after the B checkpoint "
                    "respawn."
                )

            try:
                frame = self.telemetry.get_latest(timeout=min(1.0, remaining))
            except TimeoutError:
                continue

        settle_deadline = time.monotonic() + self.respawn_settle_seconds
        while time.monotonic() < settle_deadline:
            remaining = settle_deadline - time.monotonic()
            try:
                frame = self.telemetry.get_latest(timeout=min(0.1, remaining))
            except TimeoutError:
                continue
        return frame

    def _all_reward_gates_claimed(self):
        return (
            self._reward_gate_claimed
            and self._second_reward_gate_claimed
            and self._third_reward_gate_claimed
            and all(self._additional_reward_gates_claimed)
        )

    def _initial_gate_timeout_due(self, frame):
        """True when too much race time passed without reaching a new gate.

        Before the first gate this uses initial_gate_timeout_seconds; after it,
        gate_progress_timeout_seconds since the last gate/checkpoint/respawn.
        """
        if self._gate_attempt_start_time_ms is None:
            return False
        if not self._reward_gate_claimed:
            timeout_seconds = self.initial_gate_timeout_seconds
        elif self._all_reward_gates_claimed():
            return False
        else:
            timeout_seconds = self.gate_progress_timeout_seconds
        race_time_ms = frame.get("cp.localPlayer.currentRaceTime")
        if race_time_ms is None:
            return False
        elapsed_ms = float(race_time_ms) - self._gate_attempt_start_time_ms
        return elapsed_ms >= timeout_seconds * 1000.0

    def _grind_penalty(self, gas, previous_frame, frame, elapsed, finished):
        speed = float(frame.get("spd", 0.0))
        previous_speed = float(previous_frame.get("spd", 0.0))
        acceleration = (speed - previous_speed) / max(elapsed, 1e-6)
        grinding = (
            not finished
            and gas >= self.grind_throttle_threshold
            and speed < self.grind_speed_threshold
            and acceleration < self.grind_min_acceleration
        )
        previous_grind_seconds = self._grind_seconds
        self._grind_seconds = previous_grind_seconds + elapsed if grinding else 0.0
        penalized_seconds = max(
            0.0, self._grind_seconds - self.grind_grace_seconds
        ) - max(0.0, previous_grind_seconds - self.grind_grace_seconds)
        return self.grind_penalty_per_second * penalized_seconds

    @classmethod
    def _manual_respawn_key_is_down(cls):
        return bool(
            ctypes.windll.user32.GetAsyncKeyState(
                cls.manual_respawn_virtual_key
            )
            & 0x8000
        )

    def _manual_respawn_requested(self, key_is_down):
        requested = key_is_down and not self._manual_respawn_was_down
        self._manual_respawn_was_down = key_is_down
        return requested

    def _reward_gate_time_bonus(self, race_time_ms):
        if race_time_ms is None or race_time_ms <= 0:
            return 0.0
        elapsed_seconds = float(race_time_ms) / 1000.0
        remaining_fraction = max(
            0.0,
            1.0 - elapsed_seconds / self.reward_gate_early_window_seconds,
        )
        return self.reward_gate_early_bonus * remaining_fraction

    @classmethod
    def _crosses_reward_gate(cls, previous_frame, frame):
        return cls._crosses_reward_gate_at_z(
            previous_frame, frame, cls.reward_gate_z
        )

    @classmethod
    def _crosses_second_reward_gate(cls, previous_frame, frame):
        return cls._crosses_reward_gate_at_z(
            previous_frame, frame, cls.second_reward_gate_z
        )

    @classmethod
    def _crosses_third_reward_gate(cls, previous_frame, frame):
        previous_x = float(previous_frame.get("pos.x", 0.0))
        current_x = float(frame.get("pos.x", 0.0))
        if previous_x == current_x:
            return False
        if (previous_x - cls.third_reward_gate_x) * (
            current_x - cls.third_reward_gate_x
        ) > 0.0:
            return False

        fraction = (cls.third_reward_gate_x - previous_x) / (
            current_x - previous_x
        )
        crossing_z = float(previous_frame.get("pos.z", 0.0)) + fraction * (
            float(frame.get("pos.z", 0.0))
            - float(previous_frame.get("pos.z", 0.0))
        )
        return (
            cls.third_reward_gate_z_min
            <= crossing_z
            <= cls.third_reward_gate_z_max
        )

    @staticmethod
    def _crosses_reward_gate_segment(previous_frame, frame, gate):
        previous = (
            float(previous_frame.get("pos.x", 0.0)),
            float(previous_frame.get("pos.z", 0.0)),
        )
        current = (
            float(frame.get("pos.x", 0.0)),
            float(frame.get("pos.z", 0.0)),
        )
        gate_start, gate_end = gate
        movement = (current[0] - previous[0], current[1] - previous[1])
        gate_vector = (
            gate_end[0] - gate_start[0],
            gate_end[1] - gate_start[1],
        )
        denominator = (
            movement[0] * gate_vector[1]
            - movement[1] * gate_vector[0]
        )
        if denominator == 0.0:
            return False

        offset = (gate_start[0] - previous[0], gate_start[1] - previous[1])
        movement_fraction = (
            offset[0] * gate_vector[1] - offset[1] * gate_vector[0]
        ) / denominator
        gate_fraction = (
            offset[0] * movement[1] - offset[1] * movement[0]
        ) / denominator
        return (
            0.0 <= movement_fraction <= 1.0
            and 0.0 <= gate_fraction <= 1.0
        )

    @staticmethod
    def _enters_kill_box(previous_frame, frame, region):
        x_min, x_max, z_min, z_max = region
        previous_x = float(previous_frame.get("pos.x", 0.0))
        previous_z = float(previous_frame.get("pos.z", 0.0))
        current_x = float(frame.get("pos.x", 0.0))
        current_z = float(frame.get("pos.z", 0.0))

        if (
            x_min <= previous_x <= x_max
            and z_min <= previous_z <= z_max
        ):
            return False

        delta_x = current_x - previous_x
        delta_z = current_z - previous_z
        entry_fraction = 0.0
        exit_fraction = 1.0
        for origin, delta, lower, upper in (
            (previous_x, delta_x, x_min, x_max),
            (previous_z, delta_z, z_min, z_max),
        ):
            if delta == 0.0:
                if origin < lower or origin > upper:
                    return False
                continue

            first = (lower - origin) / delta
            second = (upper - origin) / delta
            entry_fraction = max(entry_fraction, min(first, second))
            exit_fraction = min(exit_fraction, max(first, second))
            if entry_fraction > exit_fraction:
                return False

        return exit_fraction >= 0.0 and entry_fraction <= 1.0

    @classmethod
    def _crosses_reward_gate_at_z(cls, previous_frame, frame, gate_z):
        previous_z = float(previous_frame.get("pos.z", 0.0))
        current_z = float(frame.get("pos.z", 0.0))
        if previous_z == current_z:
            return False
        if (previous_z - gate_z) * (
            current_z - gate_z
        ) > 0.0:
            return False

        fraction = (gate_z - previous_z) / (
            current_z - previous_z
        )
        crossing_x = float(previous_frame.get("pos.x", 0.0)) + fraction * (
            float(frame.get("pos.x", 0.0))
            - float(previous_frame.get("pos.x", 0.0))
        )
        return cls.reward_gate_x_min <= crossing_x <= cls.reward_gate_x_max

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

    def _zero_speed_penalty(
        self, speed, elapsed, finished, previous_stationary_seconds
    ):
        if speed is None or finished or float(speed) != 0.0:
            return 0.0
        penalized_seconds = max(
            0.0, self._stationary_seconds - self.stuck_grace_seconds
        ) - max(
            0.0, previous_stationary_seconds - self.stuck_grace_seconds
        )
        return self.zero_speed_penalty_per_second * penalized_seconds

    @staticmethod
    def _observation(frame, position_origin=None, target_offset=(0.0, 0.0)):
        cp_count = frame.get("cp.localPlayer.cpCount", 0.0)
        cps_to_finish = max(
            frame.get("cp.cpsToFinish", frame.get("race.cpsToFinish", 1.0)),
            1.0,
        )
        if position_origin is None:
            position_origin = np.zeros(3, dtype=np.float32)
        relative_position = (
            TrackmaniaEnv._position(frame) - position_origin
        ) / 1000.0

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
                frame.get(
                    "sspd",
                    frame.get("vehicleState.velocity.sideSpeed", 0.0),
                ) / 100.0,
                frame.get("groundContact", 0.0),
                cp_count / cps_to_finish,
                frame.get("cp.localPlayer.currentRaceTime", 0.0) / 300_000.0,
                frame.get("cp.localPlayer.nbRespawnsRequested", 0.0) / 10.0,
                *relative_position,
                *target_offset,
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