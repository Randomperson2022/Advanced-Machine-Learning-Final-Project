"""Continuously display the TrackMania vehicle's X and Z coordinates."""

from Server import TelemetryClient


def main():
    client = TelemetryClient()
    try:
        client.wait_until_ready()
        print("Vehicle position (press Ctrl+C to stop):")

        while True:
            frame = client.get_latest()
            x = frame.get("pos.x")
            z = frame.get("pos.z")
            if x is None or z is None:
                raise RuntimeError(
                    "Telemetry frame is missing the vehicle's pos.x or pos.z."
                )
            print(f"\rX: {x:.2f} | Z: {z:.2f}", end="", flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        client.close()


if __name__ == "__main__":
    main()
