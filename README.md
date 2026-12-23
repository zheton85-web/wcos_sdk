# wcos_sdk
 24/7 headless cloud simulation sandbox (Python SDK) to pre-train collision-avoidance driving policies before CARLA.


WCOS Python SDK

WCOS (World Core OS) by Verge Dynamics is a 24/7 headless cloud simulation sandbox for pre-training collision-avoidance and crisis-response driving policies in parallel 7–10h runs before deploying to CARLA — without local 3D GPU overhead.
Your neural network or RL policy runs locally on your CPU/GPU, while WCOS streams deterministic state telemetry and physics over HTTPS.

Key Features

• Zero Local 3D Engine Overhead: Pre-train driving policies without spinning up heavy local Unreal/CARLA instances.
• Gymnasium-Style Interface (WCOSEnv): Standard reset() and step(WCOSAction) loop ready for PPO, SAC, DQN, and custom RL pipelines.
• Built-in Edge-Case & Crisis Injection: Trigger road_blockage, sudden_pedestrian, signal_failure, and storm_surge mid-episode via trigger_crisis().
• Isolated Cloud Sessions: Every (X-API-Key, X-Session-ID) pair runs in its own isolated physics environment with zero queue blocking.
• Dataset Export: Export episode telemetry logs directly to json or csv.

Installation

1. Clone this repository:bash
git clone https://github.com/zheton85-web/WCOS_sdk.git
cd WCOS_sdk
Будьте обачні, використовуючи код.
2. Install the only required dependency:bash
pip install requests
Будьте обачні, використовуючи код.

Quickstart (~2 Minutes)

1. Set your personal alpha API key as an environment variable (or pass it directly in Python):bash
export WCOS_API_KEY="your-alpha-api-key"
Будьте обачні, використовуючи код.
2. Run the verification script to test authentication, spin up a headless cloud session, and inspect telemetry:bash
python quickstart_example.py
Будьте обачні, використовуючи код.

Usage Examples


1. Gymnasium-Style RL Loop (WCOSEnv)

Use WCOSEnv to plug directly into your reinforcement learning training loop:
python
from wcos_sdk import WCOSEnv, WCOSAction

env = WCOSEnv(
    base_url="https://verge-9h1f.onrender.com/api/v1",
    api_key="your-alpha-api-key"
)

obs = env.reset(
    scenario="sudden_pedestrian",
    start_simulation=True,
    sim_config={"map": "Town01", "weather": "Clear", "vehicles": 10}
)

for _ in range(100):
    action = WCOSAction(throttle=0.5, steer=0.0, brake=0.0)
    obs, reward, done, info = env.step(action)
    if done:
        break
Будьте обачні, використовуючи код.

2. Direct REST Client (WCOSClient)

Use WCOSClient for fine-grained control, crisis injection, and dataset exports:
python
from wcos_sdk import WCOSClient

client = WCOSClient(
    base_url="https://verge-9h1f.onrender.com/api/v1",
    api_key="your-alpha-api-key"
)

client.start_simulation(map="Town01", weather="Clear", vehicles=10, agent="external_api")
client.trigger_crisis("road_blockage")

world_state = client.get_world_state()
client.send_control(throttle=0.4, steer=-0.1, brake=0.0)

dataset = client.export_dataset(fmt="json")
client.stop_simulation()
Будьте обачні, використовуючи код.

Closed Alpha Access

We are actively onboarding CARLA and RL developers into our closed alpha.
To get a personal API key, open a GitHub Issue in this repository or reply to our outreach email.

License

MIT License
