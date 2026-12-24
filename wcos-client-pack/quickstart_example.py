import os
from wcos_sdk import WCOSClient

API_URL = os.getenv("WCOS_API_URL", "https://verge-9h1f.onrender.com/api/v1")
API_KEY = os.getenv("WCOS_API_KEY", "wcos-team-01")


def main() -> None:
    client = WCOSClient(base_url=API_URL, api_key=API_KEY)
    print(f"Connected to WCOS | Session: {getattr(client, 'session_id', 'auto')}")

    reset_info = client.reset()
    print("Episode reset:", reset_info)

    for step_idx in range(5):
        client.send_control(throttle=0.65, steer=0.05, brake=0.0)
        obs = client.get_telemetry()
        print(f"Step {step_idx + 1}: telemetry={obs}")

    print("\n[OK] WCOS cloud training loop completed successfully!")


if __name__ == "__main__":
    main()
