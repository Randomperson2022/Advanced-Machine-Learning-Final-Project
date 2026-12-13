import json
import socket
import threading
import time
from collections import deque

import numpy as np
import vgamepad as vg

# Reads telemetry from the signed "Data Sender" Openplanet plugin
# (openplanet.dev plugin 731), which serves newline-delimited JSON on
# 127.0.0.1:28765. Sources used:
#   vehicle_state   pose, velocity, acceleration, inputs, engine/turbo/reactor,
#                   contact, water and per-wheel slip/surface/suspension
#                   (needs the VehicleState plugin, which ships with Openplanet)
#   player_cp_info  checkpoints passed, CP times, race time, respawns, finish
#   race_data       map, CP count, CPs to finish, laps
#                   (these two need the MLHook and MLFeedRaceData plugins)
# Unlike the tmrl gym environment, this has no reward function, no episodes and
# never resets the car: it only reports what the game sends.

HOST = "127.0.0.1"
PORT = 28765
SOURCES = ["vehicle_state", "player_cp_info", "race_data"]

relevant_data = [
    "spd", "frontSpeed", "worldVel", "dir", "left", "right", "steer",
    "throttle", "brake", "gear", "rpm",
    "groundContact", "groundDist", "vehicleState.contact.isTopContact",
    "FL.slip", "FR.slip", "RL.slip", "RR.slip",
    "FL.mat", "FR.mat", "RL.mat", "RR.mat",
    "pos", "cp.localPlayer.cpCount", "cp.localPlayer.currentRaceTime",
    "finished", "cp.localPlayer.finishTime",
    "available", "cp.localPlayer.isFinished",
    "vehicleState.dynamics.discontinuityCount",
    "cp.localPlayer.startTime", "cp.localPlayer.isSpawned",
    "spawnCount", "cp.cpsToFinish",
]
# Data Sender's defaults only broadcast every 100 ms and cap messages at 120/s,
# which silently drops most frames. These commands make it send every frame.
# They change the plugin's saved settings, so they persist across restarts.
SETUP_COMMANDS = [
    {"type": "start"},
    {"type": "client.set_service_status_telemetry", "enabled": False},
    {"type": "tcp.set_broadcast_interval", "intervalMs": 0},
    {"type": "tcp.set_max_telemetry_messages_per_second", "messagesPerSecond": 0},
    {"type": "source.set_interval", "source": "vehicle_state", "intervalMs": 1},
    {"type": "source.set_interval", "source": "player_cp_info", "intervalMs": 1},
    {"type": "source.set_interval", "source": "race_data", "intervalMs": 100},
    {"type": "sources.enable", "sources": SOURCES},
    {"type": "subscribe", "sources": SOURCES},
]

# Lists of numbers that are NOT xyz vectors (they grow with checkpoints/laps);
# they are kept as lists under frame["lists"] instead of being flattened.
VARIABLE_LISTS = {"cpTimes", "bestRaceTimes", "bestLapTimes", "timeLostToRespawnByCp",
                  "nbRespawnsByCp", "respawnTimes", "raceProgressionHistory"}

# Wheel material values (index = value sent by the game).
SURFACE_MATERIALS = [
    "Concrete", "Pavement", "Grass", "Ice", "Metal", "Sand", "Dirt", "Turbo_Deprecated",
    "DirtRoad", "Rubber", "SlidingRubber", "Test", "Rock", "Water", "Wood", "Danger",
    "Asphalt", "WetDirtRoad", "WetAsphalt", "WetPavement", "WetGrass", "Snow",
    "ResonantMetal", "GolfBall", "GolfWall", "GolfGround", "Turbo2_Deprecated",
    "Bumper_Deprecated", "NotCollidable", "FreeWheeling_Deprecated",
    "TurboRoulette_Deprecated", "WallJump", "MetalTrans", "Stone", "Player", "Trunk",
    "TechLaser", "SlidingWood", "PlayerOnly", "Tech", "TechArmor", "TechSafe", "OffZone",
    "Bullet", "TechHook", "TechGround", "TechWall", "TechArrow", "TechHook2", "Forest",
    "Wheat", "TechTarget", "PavementStair", "TechTeleport", "Energy", "TechMagnetic",
    "TurboTechMagnetic_Deprecated", "Turbo2TechMagnetic_Deprecated", "TurboWood_Deprecated",
    "Turbo2Wood_Deprecated", "FreeWheelingTechMagnetic_Deprecated",
    "FreeWheelingWood_Deprecated", "TechSuperMagnetic", "TechNucleus", "TechMagneticAccel",
    "MetalFence", "TechGravityChange", "TechGravityReset", "RubberBand", "Gravel",
    "Hack_NoGrip_Deprecated", "Bumper2_Deprecated", "NoSteering_Deprecated",
    "NoBrakes_Deprecated", "RoadIce", "RoadSynthetic", "Green", "Plastic", "DevDebug",
    "Free3", "XXX_Null",
]


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def flatten(obj, prefix, out, lists):
    """Turn nested JSON into {"a.b.c": float}. Bools become 0/1, [x, y, z]
    becomes a.x/a.y/a.z, strings are dropped, variable-length lists go to `lists`."""
    if isinstance(obj, bool) or _is_number(obj):
        out[prefix] = float(obj)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            flatten(value, f"{prefix}.{key}" if prefix else key, out, lists)
    elif isinstance(obj, list):
        name = prefix.rsplit(".", 1)[-1]
        if len(obj) == 3 and name not in VARIABLE_LISTS and all(_is_number(v) for v in obj):
            for axis, value in zip("xyz", obj):
                out[f"{prefix}.{axis}"] = float(value)
        elif obj and all(_is_number(v) for v in obj):
            lists[prefix] = list(obj)


class TelemetryClient:
    """Receives every Data Sender frame on a background thread.

    One frame is produced per vehicle_state sample (every game frame). Each
    frame is a flat dict of floats: the vehicle_state fields, plus the newest
    player_cp_info fields (prefixed "cp.") and race_data fields ("race.").
    Frames also carry "seq" (Data Sender's sample counter), "t" (ms) and
    "lists" (CP times etc.). Reconnects automatically if the game restarts.
    """

    def __init__(self, host=HOST, port=PORT, buffer_size=10_000):
        self.host = host
        self.port = port
        self.fields = []          # fixed field order for to_array(), set by wait_until_ready()
        self.connected = False
        self.errors = deque(maxlen=50)  # error messages Data Sender sent back
        self._race = {}
        self._cp = {}
        self._lists = {}
        self._frames = deque(maxlen=buffer_size)
        self._latest = None
        self._seq = 0             # frames received since this client was created
        self._returned_seq = 0    # last frame handed out by get_latest()
        self._cond = threading.Condition()
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------- public API

    def wait_until_ready(self, timeout=30.0, extras_grace=2.0):
        """Block until the car is being reported, give checkpoint/race data
        `extras_grace` seconds to show up, then fix `fields` and return it."""
        with self._cond:
            ok = self._cond.wait_for(
                lambda: self._latest is not None and self._latest.get("available") == 1.0,
                timeout)
            if not ok:
                hint = f" Last error from plugin: {self.errors[-1]}" if self.errors else ""
                raise TimeoutError(
                    f"No vehicle data from Data Sender on {self.host}:{self.port}. Is the "
                    f"plugin loaded and are you driving on a map?{hint}")
            self._cond.wait_for(lambda: self._cp and self._race, extras_grace)
            self.fields = sorted(k for k in self._latest if k != "lists")
        return self.fields

    def get_latest(self, timeout=10.0):
        """Return the newest frame, waiting until one arrives that this method
        has not returned before (so two calls never return the same frame)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._returned_seq, timeout):
                raise TimeoutError("No new telemetry frame received.")
            self._returned_seq = self._seq
            return self._latest

    def get_new_frames(self):
        """Return (and clear) every frame received since the last call, oldest first."""
        with self._cond:
            frames = list(self._frames)
            self._frames.clear()
        return frames

    def to_array(self, frame, fields=None):
        """Flatten a frame into a float32 vector in `fields` order (missing = 0)."""
        return np.array([frame.get(f, 0.0) for f in (fields or self.fields)], dtype=np.float32)

    def close(self):
        self._stop = True
        self._thread.join(timeout=2.0)

    # ------------------------------------------------------------- receiving

    def _run(self):
        while not self._stop:
            try:
                with socket.create_connection((self.host, self.port), timeout=2.0) as s:
                    s.settimeout(1.0)  # so close() is noticed even when no data arrives
                    for command in SETUP_COMMANDS:
                        s.sendall((json.dumps(command) + "\n").encode("utf-8"))
                    self.connected = True
                    self._read_loop(s)
            except (OSError, ConnectionError):
                pass
            finally:
                self.connected = False
            if not self._stop:
                time.sleep(1.0)

    def _read_loop(self, s):
        pending = b""
        while not self._stop:
            try:
                chunk = s.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                raise ConnectionError("plugin closed the connection")
            pending += chunk
            *lines, pending = pending.split(b"\n")
            for line in lines:
                if line.strip():
                    self._handle(line)

    def _handle(self, line):
        try:
            message = json.loads(line)
        except ValueError:
            return
        kind = message.get("type")
        if kind == "error":
            self.errors.append(f"{message.get('code')}: {message.get('message')}")
            return
        if kind != "snapshot":
            return  # acks and status messages

        source = message.get("source")
        data = message.get("data") or {}
        if source == "player_cp_info":
            cp, lists = {}, {}
            flatten(data, "cp", cp, lists)
            with self._cond:
                self._cp = cp
                self._lists.update(lists)
                self._cond.notify_all()
        elif source == "race_data":
            race, lists = {}, {}
            flatten(data, "race", race, lists)
            with self._cond:
                self._race = race
                self._cond.notify_all()
        elif source == "vehicle_state":
            frame, lists = {}, {}
            flatten(data, "", frame, lists)
            frame["seq"] = float(message.get("seq", 0))
            frame["t"] = float(message.get("t", 0))
            with self._cond:
                frame.update(self._cp)
                frame.update(self._race)
                frame["lists"] = {**self._lists, **lists}
                self._frames.append(frame)
                self._latest = frame
                self._seq += 1
                self._cond.notify_all()


class VirtualController:
    """An emulated Xbox 360 controller that TrackMania sees as a real gamepad.

    Needs the ViGEmBus driver (installed alongside vgamepad on Windows).
    TrackMania's default gamepad bindings: right trigger = gas,
    left trigger = brake, left stick X = steer, B = respawn.
    """

    BUTTONS = {
        "A": vg.XUSB_BUTTON.XUSB_GAMEPAD_A,
        "B": vg.XUSB_BUTTON.XUSB_GAMEPAD_B,
        "X": vg.XUSB_BUTTON.XUSB_GAMEPAD_X,
        "Y": vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,
        "START": vg.XUSB_BUTTON.XUSB_GAMEPAD_START,
        "BACK": vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK,
        "UP": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP,
        "DOWN": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN,
        "LEFT": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT,
        "RIGHT": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT,
    }

    def __init__(self):
        self.pad = vg.VX360Gamepad()
        # Give Windows/the game a moment to register the new device.
        time.sleep(1.0)

    def drive(self, gas=0.0, brake=0.0, steer=0.0):
        """Set analog inputs. gas/brake in [0, 1], steer in [-1 (left), 1 (right)]."""
        gas = min(max(gas, 0.0), 1.0)
        brake = min(max(brake, 0.0), 1.0)
        steer = min(max(steer, -1.0), 1.0)
        self.pad.right_trigger_float(value_float=gas)
        self.pad.left_trigger_float(value_float=brake)
        self.pad.left_joystick_float(x_value_float=steer, y_value_float=0.0)
        self.pad.update()

    def press(self, name, hold=0.1):
        """Tap a button by name (e.g. "A", "B", "START") for `hold` seconds."""
        button = self.BUTTONS[name.upper()]
        self.pad.press_button(button=button)
        self.pad.update()
        time.sleep(hold)
        self.pad.release_button(button=button)
        self.pad.update()

    def respawn(self):
        """Respawn at the last checkpoint (B in TrackMania's default bindings)."""
        self.release_all()
        self.press("B")

    def release_all(self):
        """Return every input to neutral."""
        self.pad.reset()
        self.pad.update()

    def close(self):
        self.release_all()
        del self.pad




# A readable subset for the console; every field is still received.
SHOWN = ["cp.localPlayer.currentRaceTime", "spd", "pos.x", "pos.y", "pos.z", "steer",
         "throttle", "gear", "groundContact", "cp.localPlayer.cpCount", "finished", ]


def main():
    client = TelemetryClient()
    fields = client.wait_until_ready()
    print(f"{len(fields)} fields per frame:")
    print(", ".join(fields))

    controller = VirtualController()
    time.sleep(3.0)

    try:
        controller.respawn()
        client.get_new_frames()  # discard frames from before the run
        received = 0
        start = time.time()
        while time.time() - start < 60.0:
            # Waits for a frame we haven't seen yet.
            latest = client.get_latest()
            received += len(client.get_new_frames())
            print(" | ".join(f"{k.rsplit('.', 1)[-1] if k.startswith('cp.') else k}="
                             f"{latest.get(k, float('nan')):.2f}" for k in SHOWN))

            steer = 0.3 if int(time.time() - start) % 4 < 2 else -0.3
            controller.drive(gas=1.0, brake=0.0, steer=steer)
        print(f"Received {received} frames in 15 s ({received / 15.0:.0f} per second)")
        if client.errors:
            print("Errors reported by Data Sender:", *client.errors, sep="\n  ")
    finally:
        controller.close()
        client.close()


if __name__ == "__main__":
    main()
