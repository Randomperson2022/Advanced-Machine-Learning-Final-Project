from tmrl.custom.tm.utils.tools import TM2020OpenPlanetClient

# Reads raw telemetry straight from the Openplanet plugin on localhost:9000.
# Unlike the tmrl gym environment, this has no reward function, no episodes and
# never resets the car: it only reports what the game sends.
FIELDS = ["speed", "distance", "x", "y", "z", "steer", "gas", "brake",
          "finished", "gear", "rpm"]


def main():
    client = TM2020OpenPlanetClient()
    while True:
        # Blocks until the plugin sends a new packet.
        data = client.retrieve_data()
        print(" | ".join(f"{name}={value:.2f}" for name, value in zip(FIELDS, data)))


if __name__ == "__main__":
    main()
