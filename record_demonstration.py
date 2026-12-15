import argparse
from pathlib import Path

import numpy as np

from Env import TrackmaniaEnv
from Server import TelemetryClient


class DemonstrationTracker:
    """Build the same reward-gate target features used by TrackmaniaEnv."""

    def __init__(self):
        self.gates = (
            (
                (TrackmaniaEnv.reward_gate_x_min, TrackmaniaEnv.reward_gate_z),
                (TrackmaniaEnv.reward_gate_x_max, TrackmaniaEnv.reward_gate_z),
            ),
            (
                (TrackmaniaEnv.reward_gate_x_min, TrackmaniaEnv.second_reward_gate_z),
                (TrackmaniaEnv.reward_gate_x_max, TrackmaniaEnv.second_reward_gate_z),
            ),
            (
                (TrackmaniaEnv.third_reward_gate_x, TrackmaniaEnv.third_reward_gate_z_min),
                (TrackmaniaEnv.third_reward_gate_x, TrackmaniaEnv.third_reward_gate_z_max),
            ),
            *TrackmaniaEnv.additional_reward_gates,
        )
        self.claimed = [False] * len(self.gates)
        self.race_start_time = None

    def observation(self, frame, position_origin, previous_frame=None):
        race_start_time = frame.get("cp.localPlayer.startTime")
        race_changed = (
            race_start_time is not None
            and race_start_time != self.race_start_time
        )
        if race_changed:
            self.race_start_time = race_start_time
            self.claimed = [False] * len(self.gates)

        if previous_frame is not None and not race_changed:
            for index, gate in enumerate(self.gates):
                if self.claimed[index]:
                    continue
                if index == 0:
                    crossed = TrackmaniaEnv._crosses_reward_gate(
                        previous_frame, frame
                    )
                elif index == 1:
                    crossed = TrackmaniaEnv._crosses_second_reward_gate(
                        previous_frame, frame
                    )
                elif index == 2:
                    crossed = TrackmaniaEnv._crosses_third_reward_gate(
                        previous_frame, frame
                    )
                else:
                    crossed = TrackmaniaEnv._crosses_reward_gate_segment(
                        previous_frame, frame, gate
                    )
                self.claimed[index] = crossed

        target_offset = self._target_offset(frame)
        return TrackmaniaEnv._observation(
            frame, position_origin, target_offset
        )

    def _target_offset(self, frame):
        position = np.asarray(
            (frame.get("pos.x", 0.0), frame.get("pos.z", 0.0)),
            dtype=np.float64,
        )
        candidates = [
            (index, gate)
            for index, gate in enumerate(self.gates)
            if not self.claimed[index]
        ]
        if not candidates:
            return (0.0, 0.0)

        _, gate = min(
            candidates,
            key=lambda item: TrackmaniaEnv._distance_to_gate_segment(
                frame, item[1]
            ),
        )
        closest_point = TrackmaniaEnv._closest_point_on_gate(frame, gate)
        if closest_point is None:
            return (0.0, 0.0)
        return tuple(np.clip((closest_point - position) / 1000.0, -1.0, 1.0))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Record one manually driven Trackmania lap for PPO warm-starting."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "demonstrations"
        / "manual_lap.npz",
        help="destination .npz file for recorded observations and actions",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    telemetry = TelemetryClient()
    observations = []
    actions = []
    try:
        telemetry.wait_until_ready()
        print("Telemetry ready. Position the car at the start of the track.")
        input("Press Enter, then drive one lap with your usual game controls...")
        telemetry.get_new_frames()
        previous_frame = telemetry.get_latest()
        position_origin = TrackmaniaEnv._position(previous_frame)
        tracker = DemonstrationTracker()

        while True:
            frame = telemetry.get_latest()
            observation = tracker.observation(
                frame, position_origin, previous_frame
            )
            action = np.asarray(
                (frame.get("steer", np.nan), frame.get("throttle", np.nan)),
                dtype=np.float32,
            )
            if (
                np.isfinite(observation).all()
                and np.isfinite(action).all()
                and -1.0 <= action[0] <= 1.0
                and 0.0 <= action[1] <= 1.0
            ):
                observations.append(observation)
                actions.append(action)

            previous_frame = frame
            if frame.get("finished", 0.0) or frame.get(
                "cp.localPlayer.isFinished", 0.0
            ):
                break

            if len(observations) % 500 == 0:
                print(f"Recorded {len(observations)} samples...")
    except KeyboardInterrupt:
        print("\nRecording stopped by user.")
    finally:
        telemetry.close()

    if not observations:
        raise RuntimeError("No valid demonstration samples were recorded.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
    )
    print(f"Saved {len(observations)} samples to {args.output}")


if __name__ == "__main__":
    main()
