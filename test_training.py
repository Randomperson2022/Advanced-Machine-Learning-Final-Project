import io
import tempfile
import unittest
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from Agent import TrackmaniaAgent
from Env import TrackmaniaEnv
from RolloutWorker import RolloutWorker
from Trainer import (
    compute_gae,
    load_demonstration,
    pretrain_from_demonstration,
    restore_checkpoint,
)


class MockEnv:
    action_space = None

    def __init__(self, terminated=False, truncated=False):
        self.terminated = terminated
        self.truncated = truncated
        self.restart_calls = 0

    def reset(self, seed=None):
        return np.zeros(16, dtype=np.float32), {}

    def step(self, action):
        return (
            np.zeros(16, dtype=np.float32),
            1.0,
            self.terminated,
            self.truncated,
            {},
        )

    def respawn_at_checkpoint(self):
        self.restart_calls += 1
        return self.reset()


class MockAgent:
    def eval(self):
        return self

    def get_action(self, observation):
        action = torch.tensor([[0.0, 0.5]])
        log_probability = torch.tensor([0.0])
        value = torch.tensor([2.0])
        return action, log_probability, value

    def __call__(self, observation):
        return None, torch.tensor([2.0])


class TrainingTests(unittest.TestCase):
    def test_load_demonstration_validates_expected_shapes_and_controls(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "demo.npz"
            np.savez(
                path,
                observations=np.zeros((2, 21), dtype=np.float32),
                actions=np.asarray([[0.5, 1.0], [-0.5, 0.25]], dtype=np.float32),
            )

            observations, actions = load_demonstration(path, 21, 2)

        self.assertEqual(observations.shape, (2, 21))
        self.assertEqual(actions.shape, (2, 2))

    def test_pretraining_updates_policy_from_demonstrated_controls(self):
        agent = TrackmaniaAgent(observation_size=21, action_size=2)
        optimizer = torch.optim.Adam(agent.parameters(), lr=1e-2)
        observations = np.zeros((4, 21), dtype=np.float32)
        actions = np.asarray(
            [[0.8, 0.9], [0.8, 0.9], [-0.8, 0.1], [-0.8, 0.1]],
            dtype=np.float32,
        )
        original_policy = agent.policy_mean.weight.detach().clone()

        loss = pretrain_from_demonstration(
            agent,
            optimizer,
            observations,
            actions,
            epochs=2,
            minibatch_size=4,
            device=torch.device("cpu"),
        )

        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(original_policy, agent.policy_mean.weight))

    def test_reward_gate_detects_plane_crossing_within_x_bounds(self):
        gate_z = TrackmaniaEnv.reward_gate_z
        previous = {"pos.x": 1200.0, "pos.z": gate_z - 10.0}
        current = {"pos.x": 1300.0, "pos.z": gate_z + 10.0}

        self.assertTrue(
            TrackmaniaEnv._crosses_reward_gate(previous, current)
        )

    def test_reward_gate_ignores_crossing_outside_x_bounds(self):
        gate_z = TrackmaniaEnv.reward_gate_z
        previous = {"pos.x": 1000.0, "pos.z": gate_z - 10.0}
        current = {"pos.x": 1100.0, "pos.z": gate_z + 10.0}

        self.assertFalse(
            TrackmaniaEnv._crosses_reward_gate(previous, current)
        )

    def test_second_reward_gate_uses_same_x_bounds(self):
        gate_z = TrackmaniaEnv.second_reward_gate_z
        previous = {"pos.x": 1180.0, "pos.z": gate_z - 10.0}
        current = {"pos.x": 1220.0, "pos.z": gate_z + 10.0}

        self.assertTrue(
            TrackmaniaEnv._crosses_second_reward_gate(previous, current)
        )

    def test_third_reward_gate_crosses_x_plane_within_z_bounds(self):
        previous = {"pos.x": 1070.0, "pos.z": 1200.0}
        current = {"pos.x": 1090.0, "pos.z": 1200.0}
        outside_z_bounds = {"pos.x": 1090.0, "pos.z": 1250.0}

        self.assertTrue(
            TrackmaniaEnv._crosses_third_reward_gate(previous, current)
        )
        self.assertFalse(
            TrackmaniaEnv._crosses_third_reward_gate(
                previous, outside_z_bounds
            )
        )

    def test_additional_reward_gates_detect_their_segments(self):
        crossings = (
            (
                {"pos.x": 1021.0, "pos.z": 1243.0},
                {"pos.x": 1049.0, "pos.z": 1211.0},
            ),
            (
                {"pos.x": 1002.5, "pos.z": 1240.0},
                {"pos.x": 1002.5, "pos.z": 1260.0},
            ),
            (
                {"pos.x": 1002.5, "pos.z": 1280.0},
                {"pos.x": 1002.5, "pos.z": 1300.0},
            ),
            (
                {"pos.x": 993.0, "pos.z": 1386.5},
                {"pos.x": 1011.0, "pos.z": 1346.5},
            ),
            (
                {"pos.x": 950.0, "pos.z": 1391.5},
                {"pos.x": 970.0, "pos.z": 1391.5},
            ),
            (
                {"pos.x": 898.0, "pos.z": 1391.5},
                {"pos.x": 918.0, "pos.z": 1391.5},
            ),
        )

        for gate, (previous, current) in zip(
            TrackmaniaEnv.additional_reward_gates, crossings
        ):
            with self.subTest(gate=gate):
                self.assertTrue(
                    TrackmaniaEnv._crosses_reward_gate_segment(
                        previous, current, gate
                    )
                )

    def test_new_additional_reward_gates_match_coordinates_and_cross(self):
        expected_gates = (
            ((839.0, 1434.0), (820.0, 1420.0)),
            ((851.0, 1593.0), (831.0, 1605.0)),
            ((828.0, 1727.0), (846.0, 1742.0)),
            ((601.0, 1720.0), (620.0, 1732.0)),
            ((604.0, 1630.0), (581.0, 1623.0)),
            ((631.0, 1583.0), (610.0, 1586.0)),
            ((698.0, 1508.0), (670.0, 1504.0)),
        )
        self.assertEqual(
            TrackmaniaEnv.additional_reward_gates[-10:-3], expected_gates
        )

        for gate in expected_gates:
            with self.subTest(gate=gate):
                start = np.asarray(gate[0], dtype=np.float64)
                end = np.asarray(gate[1], dtype=np.float64)
                midpoint = (start + end) / 2.0
                normal = np.array((end[1] - start[1], start[0] - end[0]))
                normal /= np.linalg.norm(normal)
                previous = {
                    "pos.x": midpoint[0] - normal[0],
                    "pos.z": midpoint[1] - normal[1],
                }
                current = {
                    "pos.x": midpoint[0] + normal[0],
                    "pos.z": midpoint[1] + normal[1],
                }

                self.assertTrue(
                    TrackmaniaEnv._crosses_reward_gate_segment(
                        previous, current, gate
                    )
                )

    def test_latest_additional_reward_gates_match_coordinates_and_cross(self):
        expected_gates = (
            ((805.0, 1503.0), (829.0, 1506.0)),
            ((747.0, 1786.0), (745.0, 1765.0)),
            ((827.0, 1597.0), (844.0, 1583.0)),
        )
        self.assertEqual(TrackmaniaEnv.additional_reward_gates[-3:], expected_gates)

        for gate in expected_gates:
            with self.subTest(gate=gate):
                start = np.asarray(gate[0], dtype=np.float64)
                end = np.asarray(gate[1], dtype=np.float64)
                midpoint = (start + end) / 2.0
                normal = np.array((end[1] - start[1], start[0] - end[0]))
                normal /= np.linalg.norm(normal)
                previous = {
                    "pos.x": midpoint[0] - normal[0],
                    "pos.z": midpoint[1] - normal[1],
                }
                current = {
                    "pos.x": midpoint[0] + normal[0],
                    "pos.z": midpoint[1] + normal[1],
                }

                self.assertTrue(
                    TrackmaniaEnv._crosses_reward_gate_segment(
                        previous, current, gate
                    )
                )

    def test_reward_gate_distance_uses_nearest_point_on_gate(self):
        distance = TrackmaniaEnv._distance_to_reward_gate(
            {"pos.x": 1200.0, "pos.z": 1340.0}
        )

        self.assertAlmostEqual(distance, np.sqrt(500.0))

    def test_gate_timeout_reports_closest_observed_distance(self):
        previous_frame = {
            "pos.x": 0.0,
            "pos.z": 0.0,
            "spd": 50.0,
            "worldVel.z": 50.0,
            "dir.z": 1.0,
            "cp.localPlayer.startTime": 1.0,
            "cp.localPlayer.currentRaceTime": 0.0,
        }
        current_frame = {
            **previous_frame,
            "pos.x": 1000.0,
            "pos.z": 1000.0,
            "cp.localPlayer.currentRaceTime": 15_000.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ), patch(
            "Env.TrackmaniaEnv._manual_respawn_key_is_down",
            return_value=False,
        ), patch("Env.time.sleep"):
            env = TrackmaniaEnv(step_seconds=0.001)
            telemetry_client.return_value.get_latest.return_value = current_frame
            env._previous_frame = previous_frame
            env._episode_start = time.monotonic()
            env._position_origin = np.zeros(3, dtype=np.float32)
            env._gate_race_start_time = 1.0
            env._gate_attempt_start_time_ms = 0.0
            env._gate_attempt_closest_distance = (
                env._distance_to_reward_gate(previous_frame)
            )
            output = io.StringIO()

            with redirect_stdout(output):
                _, _, _, _, info = env.step(
                    np.array([0.0, 1.0], dtype=np.float32)
                )

        self.assertTrue(info["initial_gate_timeout_respawned"])
        self.assertIn("checkpoint not crossed before gate timeout", output.getvalue())
        self.assertIn("396.6 m", output.getvalue())

    def test_crossing_reward_gate_is_reported(self):
        gate_z = TrackmaniaEnv.reward_gate_z
        previous_frame = {
            "pos.x": 1400.0,
            "pos.z": gate_z - 10.0,
            "spd": 50.0,
            "worldVel.z": 50.0,
            "dir.z": 1.0,
            "cp.localPlayer.startTime": 1.0,
            "cp.localPlayer.currentRaceTime": 1000.0,
        }
        current_frame = {
            **previous_frame,
            "pos.z": gate_z + 10.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ), patch(
            "Env.TrackmaniaEnv._manual_respawn_key_is_down",
            return_value=False,
        ), patch("Env.time.sleep"), redirect_stdout(io.StringIO()) as output:
            env = TrackmaniaEnv(step_seconds=0.001)
            telemetry_client.return_value.get_latest.return_value = current_frame
            env._previous_frame = previous_frame
            env._episode_start = time.monotonic()
            env._position_origin = np.zeros(3, dtype=np.float32)
            env._gate_race_start_time = 1.0
            env._gate_attempt_start_time_ms = 0.0
            env._gate_attempt_closest_distance = 10.0

            _, _, _, _, info = env.step(
                np.array([0.0, 1.0], dtype=np.float32)
            )

        self.assertTrue(info["reward_checkpoint_crossed"])
        self.assertIn("Reward checkpoint crossed.", output.getvalue())

    def test_second_reward_gate_rewards_without_initial_gate_timeout(self):
        gate_z = TrackmaniaEnv.second_reward_gate_z
        previous_frame = {
            "pos.x": 1200.0,
            "pos.z": gate_z - 10.0,
            "spd": 50.0,
            "worldVel.z": 50.0,
            "dir.z": 1.0,
            "cp.localPlayer.startTime": 1.0,
            "cp.localPlayer.currentRaceTime": 14_000.0,
        }
        current_frame = {
            **previous_frame,
            "pos.z": gate_z + 10.0,
            "cp.localPlayer.currentRaceTime": 20_000.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ), patch(
            "Env.TrackmaniaEnv._manual_respawn_key_is_down",
            return_value=False,
        ), patch("Env.time.sleep"), redirect_stdout(io.StringIO()):
            env = TrackmaniaEnv(step_seconds=0.001)
            telemetry_client.return_value.get_latest.return_value = current_frame
            env._previous_frame = previous_frame
            env._episode_start = time.monotonic()
            env._position_origin = np.zeros(3, dtype=np.float32)
            env._gate_race_start_time = 1.0
            env._gate_attempt_start_time_ms = 0.0
            env._reward_gate_claimed = True

            _, _, _, _, info = env.step(
                np.array([0.0, 1.0], dtype=np.float32)
            )

        self.assertTrue(info["reward_gate_2_crossed"])
        self.assertTrue(info["reward_checkpoint_crossed"])
        self.assertFalse(info["initial_gate_timeout_respawned"])
        self.assertGreater(info["reward_gate_bonus"], 0.0)

    def test_third_reward_gate_awards_reward(self):
        previous_frame = {
            "pos.x": 1070.0,
            "pos.z": 1200.0,
            "spd": 50.0,
            "worldVel.z": 50.0,
            "dir.z": 1.0,
            "cp.localPlayer.startTime": 1.0,
            "cp.localPlayer.currentRaceTime": 14_000.0,
        }
        current_frame = {
            **previous_frame,
            "pos.x": 1090.0,
            "cp.localPlayer.currentRaceTime": 20_000.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ), patch(
            "Env.TrackmaniaEnv._manual_respawn_key_is_down",
            return_value=False,
        ), patch("Env.time.sleep"), redirect_stdout(io.StringIO()):
            env = TrackmaniaEnv(step_seconds=0.001)
            telemetry_client.return_value.get_latest.return_value = current_frame
            env._previous_frame = previous_frame
            env._episode_start = time.monotonic()
            env._position_origin = np.zeros(3, dtype=np.float32)
            env._gate_race_start_time = 1.0
            env._gate_attempt_start_time_ms = 20_000.0
            env._reward_gate_claimed = True

            _, _, _, _, info = env.step(
                np.array([0.0, 1.0], dtype=np.float32)
            )

        self.assertTrue(info["reward_gate_3_crossed"])
        self.assertTrue(info["reward_checkpoint_crossed"])
        self.assertGreater(info["reward_gate_bonus"], 0.0)

    def test_additional_reward_gate_awards_reward(self):
        previous_frame = {
            "pos.x": 1021.0,
            "pos.z": 1243.0,
            "spd": 50.0,
            "worldVel.z": 50.0,
            "dir.z": 1.0,
            "cp.localPlayer.startTime": 1.0,
            "cp.localPlayer.currentRaceTime": 20_000.0,
        }
        current_frame = {
            **previous_frame,
            "pos.x": 1049.0,
            "pos.z": 1211.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ), patch(
            "Env.TrackmaniaEnv._manual_respawn_key_is_down",
            return_value=False,
        ), patch("Env.time.sleep"), redirect_stdout(io.StringIO()):
            env = TrackmaniaEnv(step_seconds=0.001)
            telemetry_client.return_value.get_latest.return_value = current_frame
            env._previous_frame = previous_frame
            env._episode_start = time.monotonic()
            env._position_origin = np.zeros(3, dtype=np.float32)
            env._gate_race_start_time = 1.0
            env._gate_attempt_start_time_ms = 20_000.0
            env._reward_gate_claimed = True

            _, _, _, _, info = env.step(
                np.array([0.0, 1.0], dtype=np.float32)
            )

        self.assertTrue(info["reward_gate_4_crossed"])
        self.assertTrue(info["reward_checkpoint_crossed"])
        self.assertGreater(info["reward_gate_bonus"], 0.0)

    def test_reward_gate_bonus_is_larger_for_earlier_crossings(self):
        with patch("Env.TelemetryClient"), patch("Env.VirtualController"):
            env = TrackmaniaEnv()

        early_bonus = env._reward_gate_time_bonus(10_000)
        late_bonus = env._reward_gate_time_bonus(50_000)

        self.assertGreater(early_bonus, late_bonus)
        self.assertEqual(env._reward_gate_time_bonus(60_000), 0.0)
        self.assertEqual(env._reward_gate_time_bonus(None), 0.0)

    def test_reward_gate_resets_only_when_race_start_changes(self):
        with patch("Env.TelemetryClient"), patch("Env.VirtualController"):
            env = TrackmaniaEnv()

        self.assertTrue(env._sync_reward_gate_race({"cp.localPlayer.startTime": 10}))
        env._reward_gate_claimed = True
        env._second_reward_gate_claimed = True
        env._third_reward_gate_claimed = True
        env._additional_reward_gates_claimed[0] = True
        self.assertFalse(env._sync_reward_gate_race({"cp.localPlayer.startTime": 10}))
        self.assertTrue(env._reward_gate_claimed)
        self.assertTrue(env._second_reward_gate_claimed)
        self.assertTrue(env._third_reward_gate_claimed)
        self.assertTrue(env._additional_reward_gates_claimed[0])
        self.assertTrue(env._sync_reward_gate_race({"cp.localPlayer.startTime": 20}))
        self.assertFalse(env._reward_gate_claimed)
        self.assertFalse(env._second_reward_gate_claimed)
        self.assertFalse(env._third_reward_gate_claimed)
        self.assertFalse(env._additional_reward_gates_claimed[0])

    def test_initial_gate_timeout_uses_race_time_and_restarts_after_respawn(self):
        with patch("Env.TelemetryClient"), patch("Env.VirtualController"):
            env = TrackmaniaEnv()
        env._gate_attempt_start_time_ms = 10_000.0

        self.assertFalse(
            env._initial_gate_timeout_due(
                {"cp.localPlayer.currentRaceTime": 24_999.0}
            )
        )
        self.assertTrue(
            env._initial_gate_timeout_due(
                {"cp.localPlayer.currentRaceTime": 25_000.0}
            )
        )

        env._restart_gate_attempt(
            {"cp.localPlayer.currentRaceTime": 25_000.0}
        )
        self.assertFalse(
            env._initial_gate_timeout_due(
                {"cp.localPlayer.currentRaceTime": 25_000.0}
            )
        )

    def test_manual_respawn_hotkey_triggers_once_per_press(self):
        with patch("Env.TelemetryClient"), patch("Env.VirtualController"):
            env = TrackmaniaEnv()

        self.assertTrue(env._manual_respawn_requested(True))
        self.assertFalse(env._manual_respawn_requested(True))
        self.assertFalse(env._manual_respawn_requested(False))
        self.assertTrue(env._manual_respawn_requested(True))

    def test_manual_respawn_applies_extra_penalty(self):
        previous_frame = {
            "pos.x": 900.0,
            "pos.z": 1000.0,
            "spd": 50.0,
            "worldVel.z": 50.0,
            "dir.z": 1.0,
            "cp.localPlayer.startTime": 1.0,
            "cp.localPlayer.currentRaceTime": 1000.0,
            "cp.localPlayer.nbRespawnsRequested": 0.0,
        }
        current_frame = {
            **previous_frame,
            "cp.localPlayer.currentRaceTime": 1050.0,
            "cp.localPlayer.nbRespawnsRequested": 1.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ), patch(
            "Env.TrackmaniaEnv._manual_respawn_key_is_down",
            return_value=True,
        ), patch("Env.time.sleep"):
            env = TrackmaniaEnv(step_seconds=0.001)
            telemetry_client.return_value.get_latest.return_value = current_frame
            env._previous_frame = previous_frame
            env._episode_start = time.monotonic()
            env._position_origin = env._position(previous_frame)
            env._gate_race_start_time = 1.0
            env._gate_attempt_start_time_ms = 1000.0

            _, reward, _, _, info = env.step(
                np.array([0.0, 1.0], dtype=np.float32)
            )

        self.assertEqual(info["manual_respawn_penalty"], 4.0)
        self.assertEqual(info["respawns_added"], 1)
        self.assertAlmostEqual(reward, -5.0, delta=0.01)

    def test_kill_box_respawns_and_applies_manual_extra_penalty(self):
        previous_frame = {
            "pos.x": 1200.0,
            "pos.z": 1300.0,
            "spd": 50.0,
            "worldVel.z": 50.0,
            "dir.z": 1.0,
            "cp.localPlayer.startTime": 1.0,
            "cp.localPlayer.currentRaceTime": 10_000.0,
            "cp.localPlayer.nbRespawnsRequested": 0.0,
        }
        current_frame = {
            **previous_frame,
            "pos.x": 1218.0,
            "cp.localPlayer.currentRaceTime": 10_050.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ) as controller, patch(
            "Env.TrackmaniaEnv._manual_respawn_key_is_down",
            return_value=False,
        ), patch("Env.time.sleep"), redirect_stdout(io.StringIO()):
            env = TrackmaniaEnv(step_seconds=0.001)
            telemetry_client.return_value.get_latest.return_value = current_frame
            env._previous_frame = previous_frame
            env._episode_start = time.monotonic()
            env._position_origin = env._position(previous_frame)
            env._reward_gate_claimed = True
            env._gate_race_start_time = 1.0
            env._gate_attempt_start_time_ms = 10_000.0

            _, reward, _, _, info = env.step(
                np.array([0.0, 1.0], dtype=np.float32)
            )

        controller.return_value.respawn.assert_called_once_with()
        self.assertTrue(info["kill_box_triggered"])
        self.assertEqual(info["kill_box_penalty"], 4.0)
        self.assertAlmostEqual(reward, -4.0, delta=0.01)

    def test_second_kill_box_covers_x_and_z_ranges(self):
        previous = {"pos.x": 1100.0, "pos.z": 1200.0}
        current = {"pos.x": 1100.0, "pos.z": 1220.0}
        outside_previous = {"pos.x": 1160.0, "pos.z": 1200.0}
        outside_current = {"pos.x": 1160.0, "pos.z": 1220.0}
        inside_box = {"pos.x": 1100.0, "pos.z": 1213.0}
        second_kill_box = TrackmaniaEnv.kill_box_regions[1]

        self.assertTrue(
            TrackmaniaEnv._enters_kill_box(
                previous, current, second_kill_box
            )
        )
        self.assertFalse(
            TrackmaniaEnv._enters_kill_box(
                outside_previous, outside_current, second_kill_box
            )
        )
        self.assertFalse(
            TrackmaniaEnv._enters_kill_box(
                inside_box, current, second_kill_box
            )
        )

    def test_third_kill_box_covers_requested_x_and_z_ranges(self):
        kill_box = TrackmaniaEnv.kill_box_regions[2]
        previous = {"pos.x": 1184.0, "pos.z": 1300.0}
        current = {"pos.x": 1186.0, "pos.z": 1300.0}
        outside_previous = {"pos.x": 1184.0, "pos.z": 1351.0}
        outside_current = {"pos.x": 1186.0, "pos.z": 1351.0}
        outside_x_previous = {"pos.x": 1183.0, "pos.z": 1300.0}
        outside_x_current = {"pos.x": 1184.0, "pos.z": 1300.0}

        self.assertTrue(
            TrackmaniaEnv._enters_kill_box(previous, current, kill_box)
        )
        self.assertFalse(
            TrackmaniaEnv._enters_kill_box(
                outside_previous, outside_current, kill_box
            )
        )
        self.assertFalse(
            TrackmaniaEnv._enters_kill_box(
                outside_x_previous, outside_x_current, kill_box
            )
        )

    def test_new_kill_boxes_cover_requested_x_and_z_ranges(self):
        cases = (
            (
                TrackmaniaEnv.kill_box_regions[3],
                {"pos.x": 800.0, "pos.z": 1500.0},
                {"pos.x": 802.0, "pos.z": 1500.0},
                {"pos.x": 800.0, "pos.z": 1533.0},
                {"pos.x": 802.0, "pos.z": 1533.0},
            ),
            (
                TrackmaniaEnv.kill_box_regions[4],
                {"pos.x": 828.0, "pos.z": 1500.0},
                {"pos.x": 830.0, "pos.z": 1500.0},
                {"pos.x": 828.0, "pos.z": 1535.0},
                {"pos.x": 830.0, "pos.z": 1535.0},
            ),
        )

        for region, previous, current, outside_previous, outside_current in cases:
            with self.subTest(region=region):
                self.assertTrue(
                    TrackmaniaEnv._enters_kill_box(
                        previous, current, region
                    )
                )
                self.assertFalse(
                    TrackmaniaEnv._enters_kill_box(
                        outside_previous, outside_current, region
                    )
                )

    def test_zero_speed_penalty_waits_for_stuck_grace_period(self):
        with patch("Env.TelemetryClient"), patch("Env.VirtualController"):
            env = TrackmaniaEnv()

        env._stationary_seconds = 0.05
        self.assertAlmostEqual(
            env._zero_speed_penalty(
                0.0, 0.05, finished=False, previous_stationary_seconds=0.0
            ),
            0.0,
        )

        env._stationary_seconds = 5.05
        self.assertAlmostEqual(
            env._zero_speed_penalty(
                0.0, 0.05, finished=False, previous_stationary_seconds=5.0
            ),
            0.25,
        )
        self.assertEqual(
            env._zero_speed_penalty(
                0.1, 0.05, finished=False, previous_stationary_seconds=5.0
            ),
            0.0,
        )
        self.assertEqual(
            env._zero_speed_penalty(
                0.0, 0.05, finished=True, previous_stationary_seconds=5.0
            ),
            0.0,
        )
        self.assertEqual(
            env._zero_speed_penalty(
                None, 0.05, finished=False, previous_stationary_seconds=5.0
            ),
            0.0,
        )

    def test_observation_space_matches_observation_size(self):
        with patch("Env.TelemetryClient"), patch("Env.VirtualController"):
            env = TrackmaniaEnv()

        self.assertEqual(env.observation_space.shape, (21,))

    def test_observation_includes_position_relative_to_reset(self):
        frame = {"pos.x": 1400.0, "pos.y": 25.0, "pos.z": -250.0}
        origin = np.array([1000.0, 0.0, 0.0], dtype=np.float32)

        observation = TrackmaniaEnv._observation(frame, origin)

        self.assertEqual(observation.shape, (21,))
        np.testing.assert_allclose(observation[16:19], [0.4, 0.025, -0.25])
        np.testing.assert_allclose(observation[19:21], [0.0, 0.0])

    def test_target_offset_points_to_nearest_unclaimed_gate(self):
        with patch("Env.TelemetryClient"), patch("Env.VirtualController"):
            env = TrackmaniaEnv()

        frame = {"pos.x": 1200.0, "pos.z": 1200.0}
        np.testing.assert_allclose(
            env._reward_gate_target_offset(frame), [0.0, 0.065]
        )

        env._second_reward_gate_claimed = True
        np.testing.assert_allclose(
            env._reward_gate_target_offset(frame), [-0.12, 0.0]
        )

    def test_step_rewards_progress_toward_nearest_unclaimed_gate(self):
        previous_frame = {
            "pos.x": 1200.0,
            "pos.y": 0.0,
            "pos.z": 1200.0,
            "spd": 10.0,
            "worldVel.z": 10.0,
            "dir.z": 1.0,
            "cp.localPlayer.startTime": 1.0,
            "cp.localPlayer.currentRaceTime": 0.0,
        }
        current_frame = {
            **previous_frame,
            "pos.z": 1210.0,
            "cp.localPlayer.currentRaceTime": 100.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ), patch("Env.TrackmaniaEnv._manual_respawn_key_is_down", return_value=False), patch(
            "Env.time.sleep"
        ):
            env = TrackmaniaEnv(step_seconds=0.001)
            telemetry_client.return_value.get_latest.return_value = current_frame
            env._previous_frame = previous_frame
            env._episode_start = time.monotonic()
            env._position_origin = np.zeros(3, dtype=np.float32)
            env._gate_race_start_time = 1.0
            env._gate_attempt_start_time_ms = 0.0

            _, reward, _, _, info = env.step(
                np.array([0.0, 1.0], dtype=np.float32)
            )

        # 10 m closer to the gate at reward_gate_progress_per_meter.
        self.assertAlmostEqual(
            info["reward_gate_progress"],
            10.0 * env.reward_gate_progress_per_meter,
            places=5,
        )
        self.assertGreater(reward, 0.0)

    def test_reset_uses_b_respawn_after_episode_end(self):
        frame = {
            "pos.x": 1000.0,
            "pos.z": 1000.0,
            "cp.localPlayer.startTime": 20.0,
            "cp.localPlayer.currentRaceTime": 0.0,
            "cp.localPlayer.nbRespawnsRequested": 1.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ) as controller:
            env = TrackmaniaEnv()
            env._ready = True
            env._episode_ended = True
            env._previous_respawns = 0
            env.respawn_settle_seconds = 0.0
            telemetry_client.return_value.get_latest.return_value = frame

            observation, _ = env.reset()

            self.assertEqual(env._episode_race_start_time, 20.0)
            self.assertFalse(env._episode_ended)
            self.assertEqual(observation.shape, (21,))
            controller.return_value.respawn.assert_called_once_with()

    def test_checkpoint_respawn_updates_respawn_baseline_without_penalty(self):
        previous_frame = {
            "pos.x": 900.0,
            "pos.y": 0.0,
            "pos.z": 1000.0,
            "spd": 50.0,
            "worldVel.z": 50.0,
            "dir.z": 1.0,
            "cp.localPlayer.startTime": 1.0,
            "cp.localPlayer.currentRaceTime": 20_000.0,
            "cp.localPlayer.nbRespawnsRequested": 2.0,
        }
        respawned_frame = {
            **previous_frame,
            "pos.z": 990.0,
            "cp.localPlayer.nbRespawnsRequested": 3.0,
        }
        next_frame = {
            **respawned_frame,
            "pos.z": 995.0,
            "cp.localPlayer.currentRaceTime": 20_050.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ) as controller, patch(
            "Env.TrackmaniaEnv._manual_respawn_key_is_down",
            return_value=False,
        ), patch("Env.time.sleep"):
            env = TrackmaniaEnv(step_seconds=0.001)
            telemetry_client.return_value.get_latest.side_effect = [
                respawned_frame,
                next_frame,
            ]
            env._previous_frame = previous_frame
            env._previous_cp_count = 0
            env._previous_respawns = 2
            env._episode_start = time.monotonic()
            env._episode_race_start_time = 1.0
            env._gate_race_start_time = 1.0
            env._position_origin = env._position(previous_frame)
            env.respawn_settle_seconds = 0.0

            env.respawn_at_checkpoint()
            _, _, _, _, info = env.step(
                np.array([0.0, 1.0], dtype=np.float32)
            )

        controller.return_value.respawn.assert_called_once_with()
        self.assertEqual(info["respawns_added"], 0)

    def test_respawn_wait_does_not_require_respawn_counter_to_change(self):
        frame = {
            "pos.x": 960.0,
            "pos.z": 1390.0,
            "cp.localPlayer.nbRespawnsRequested": 0.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ):
            env = TrackmaniaEnv()
            env.respawn_settle_seconds = 0.0
            telemetry_client.return_value.get_latest.return_value = frame

            received_frame = env._wait_for_respawn()

        self.assertIs(received_frame, frame)

    def test_worker_respawns_at_checkpoint_between_updates(self):
        env = MockEnv()
        worker = RolloutWorker(env, MockAgent(), "cpu")
        worker.collect(1)
        worker.episode_return = 3.0

        interrupted_return = worker.respawn_at_checkpoint_for_update()

        self.assertEqual(env.restart_calls, 1)
        self.assertEqual(interrupted_return, 3.0)
        self.assertEqual(worker.episode_return, 0.0)
        np.testing.assert_array_equal(
            worker.observation, np.zeros(16, dtype=np.float32)
        )

    def test_worker_skips_duplicate_respawn_after_terminal_last_step(self):
        env = MockEnv(terminated=True)
        worker = RolloutWorker(env, MockAgent(), "cpu")
        worker.collect(1)

        interrupted_return = worker.respawn_at_checkpoint_for_update()

        self.assertEqual(env.restart_calls, 0)
        self.assertIsNone(interrupted_return)

    def test_default_reward_does_not_pay_for_speed_without_progress(self):
        frame = {
            "spd": 50.0,
            "worldVel.z": 50.0,
            "dir.z": 1.0,
        }
        with patch("Env.TelemetryClient") as telemetry_client, patch(
            "Env.VirtualController"
        ), patch(
            "Env.TrackmaniaEnv._manual_respawn_key_is_down",
            return_value=False,
        ):
            env = TrackmaniaEnv(step_seconds=0.001)
            telemetry_client.return_value.get_latest.return_value = frame
            env._previous_frame = frame
            env._episode_start = time.monotonic()
            env._position_origin = np.zeros(3, dtype=np.float32)

            _, reward, _, _, info = env.step(
                np.array([0.0, 1.0], dtype=np.float32)
            )

        self.assertEqual(info["forward_speed_reward"], 0.0)
        self.assertLessEqual(reward, 0.0)

    def test_policy_can_choose_zero_throttle(self):
        agent = TrackmaniaAgent(observation_size=21, action_size=2)
        with torch.no_grad():
            agent.policy_mean.weight.zero_()
            agent.policy_mean.bias[:] = torch.tensor([0.0, -20.0])
            agent.log_std.fill_(-20.0)

        action, _, _ = agent.get_action(torch.zeros((1, 21)))

        self.assertLess(float(action[0, 1]), 0.01)

    def test_legacy_checkpoint_migrates_observation_weights(self):
        legacy_agent = TrackmaniaAgent(observation_size=16, action_size=2)
        agent = TrackmaniaAgent(observation_size=21, action_size=2)
        optimizer = torch.optim.Adam(agent.parameters())
        legacy_weight = legacy_agent.shared[0].weight.detach().clone()
        checkpoint = {
            "model_state_dict": legacy_agent.state_dict(),
            "policy_version": 1,
        }

        optimizer_restored = restore_checkpoint(checkpoint, agent, optimizer)

        self.assertFalse(optimizer_restored)
        self.assertTrue(
            torch.equal(agent.shared[0].weight[:, :16], legacy_weight)
        )
        self.assertTrue(
            torch.count_nonzero(agent.shared[0].weight[:, 16:]) == 0
        )

    def test_truncated_rollout_bootstraps_from_final_observation(self):
        env = MockEnv(truncated=True)
        worker = RolloutWorker(env, MockAgent(), "cpu")
        rollout = worker.collect(1)
        self.assertEqual(float(rollout["next_values"][0]), 2.0)
        self.assertEqual(float(rollout["dones"][0]), 1.0)
        advantages, returns = compute_gae(rollout, 0.99, 0.95)
        self.assertAlmostEqual(float(advantages[0]), 0.98, places=5)
        self.assertAlmostEqual(float(returns[0]), 2.98, places=5)

    def test_terminated_rollout_does_not_bootstrap(self):
        env = MockEnv(terminated=True)
        worker = RolloutWorker(env, MockAgent(), "cpu")
        rollout = worker.collect(1)
        self.assertEqual(float(rollout["next_values"][0]), 0.0)
        self.assertEqual(float(rollout["terminated"][0]), 1.0)

    def test_gae_masks_terminal_state(self):
        rollout = {
            "rewards": torch.tensor([1.0, 1.0]),
            "values": torch.tensor([0.0, 0.0]),
            "next_values": torch.tensor([0.0, 0.0]),
            "terminated": torch.tensor([0.0, 1.0]),
            "dones": torch.tensor([0.0, 1.0]),
        }
        advantages, returns = compute_gae(rollout, 0.99, 0.95)
        self.assertTrue(torch.allclose(advantages, torch.tensor([1.9405, 1.0]), atol=1e-4))
        self.assertTrue(torch.allclose(returns, torch.tensor([1.9405, 1.0]), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
