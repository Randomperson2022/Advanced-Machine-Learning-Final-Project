import time

import vgamepad as vg
from tmrl.custom.tm.utils.tools import TM2020OpenPlanetClient

# Reads raw telemetry straight from the Openplanet plugin on localhost:9000.
# Unlike the tmrl gym environment, this has no reward function, no episodes and
# never resets the car: it only reports what the game sends.
FIELDS = ["speed", "distance", "x", "y", "z", "steer", "gas", "brake",
          "finished", "gear", "rpm"]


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


def main():
    client = TM2020OpenPlanetClient()
    controller = VirtualController()
    time.sleep(3.0)

    try:
        controller.respawn()
        start = time.time()
        while time.time() - start < 15.0:
            # Blocks until the plugin sends a new packet.
            data = client.retrieve_data()
            telemetry = dict(zip(FIELDS, data))
            print(" | ".join(f"{k}={v:.2f}" for k, v in telemetry.items()))

            steer = 0.3 if int(time.time() - start) % 4 < 2 else -0.3
            controller.drive(gas=1.0, brake=0.0, steer=steer)
    finally:
        controller.close()


if __name__ == "__main__":
    main()
