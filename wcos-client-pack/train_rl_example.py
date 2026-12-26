import argparse
import json
import math
import os
import random
import time
from wcos_sdk import WCOSEnv, WCOSAction

API_URL = os.getenv("WCOS_API_URL", "https://verge-9h1f.onrender.com")
API_KEY = os.getenv("WCOS_API_KEY", "your-alpha-api-key")

SCENARIOS = ["road_blockage", "sudden_pedestrian", "signal_failure", "storm_surge"]


class LightweightRLPolicy:
    """
    Real online Reinforcement Learning policy (Evolution Strategies / Policy Search)
    in pure Python — zero heavy dependencies required.
    Learns weights mapping 5 normalized state features -> 3 continuous actions
    (throttle, steer, brake) to maximize collision-free progress.
    """

    def __init__(self, lr: float = 0.04, sigma: float = 0.12):
        self.lr = lr
        self.sigma = sigma
        self.weights = [
            [0.3, 0.8, 0.0, -0.2, 0.0, 0.4],   # throttle weights
            [0.0, -0.3, -0.8, -0.6, 0.0, 0.0], # steer weights
            [-0.2, -0.9, 0.0, 0.1, 0.5, -0.3], # brake weights
        ]
        self.best_weights = [row[:] for row in self.weights]

    def extract_features(self, obs) -> list[float]:
        dist = obs.closest_actor_distance_m or obs.distance_to_closest_obstacle_m or 100.0
        norm_speed = min(obs.ego_speed_kmh / 80.0, 1.5)
        norm_dist = min(dist / 50.0, 2.0)
        norm_lane = max(-2.0, min(obs.lane_offset / 2.0, 2.0))
        norm_angle = max(-2.0, min(obs.route_angle / 45.0, 2.0))
        danger_flag = 1.0 if dist < 15.0 else 0.0
        return [norm_speed, norm_dist, norm_lane, norm_angle, danger_flag, 1.0]

    def sample_perturbation(self) -> list[list[float]]:
        return [[random.gauss(0.0, self.sigma) for _ in range(6)] for _ in range(3)]

    def act(self, obs, noise: list[list[float]] | None = None) -> WCOSAction:
        x = self.extract_features(obs)
        raw_out = []
        for i in range(3):
            val = 0.0
            for j in range(6):
                w = self.weights[i][j] + (noise[i][j] if noise else 0.0)
                val += w * x[j]
            raw_out.append(val)

        throttle = 1.0 / (1.0 + math.exp(-raw_out[0]))
        steer = math.tanh(raw_out[1])
        brake = 1.0 / (1.0 + math.exp(-raw_out[2]))

        if brake > 0.55:
            throttle = 0.0
        else:
            brake = 0.0

        return WCOSAction(
            throttle=round(throttle, 4),
            steer=round(steer, 4),
            brake=round(brake, 4),
        )

    def update(self, noise: list[list[float]], advantage: float):
        clipped_adv = max(-3.0, min(advantage, 3.0))
        for i in range(3):
            for j in range(6):
                self.weights[i][j] += self.lr * clipped_adv * noise[i][j]


def run_long_pretraining(hours: float = 7.0, max_steps_per_episode: int = 500):
    env = WCOSEnv(
        base_url=API_URL,
        api_key=API_KEY,
        timeout=15.0,
        step_delay=0.02,
    )
    agent = LightweightRLPolicy(lr=0.04, sigma=0.12)

    deadline = time.time() + (hours * 3600)
    episode = 0
    total_steps = 0
    baseline_reward = 0.0
    best_reward = float("-inf")
    start_time = time.time()

    print(f"=== WCOS Online RL Pre-Training ({hours}h run) ===")
    print(f"Target endpoint: {API_URL} | Session: {env.client.session_id}")

    try:
        while time.time() < deadline:
            episode += 1
            scenario = random.choice(SCENARIOS)
            noise = agent.sample_perturbation()

            try:
                obs = env.reset(
                    scenario=scenario,
                    start_simulation=(episode == 1),
                    sim_config={
                        "map": "Town01",
                        "weather": "Clear",
                        "vehicles": 15,
                        "agent": "external_api",
                    },
                )
            except Exception as e:
                print(f"[WARN] Network/reset retry on episode {episode}: {e}")
                time.sleep(3.0)
                continue

            episode_reward = 0.0
            for step in range(1, max_steps_per_episode + 1):
                action = agent.act(obs, noise=noise)
                try:
                    next_obs, reward, done, info = env.step(action)
                except Exception as e:
                    print(f"[WARN] Step retry at ep {episode} step {step}: {e}")
                    time.sleep(2.0)
                    break

                if next_obs.crashed:
                    reward -= 25.0

                episode_reward += reward
                total_steps += 1
                obs = next_obs
                if done:
                    break

            if episode == 1:
                baseline_reward = episode_reward
            advantage = (episode_reward - baseline_reward) / (abs(baseline_reward) + 10.0)
            agent.update(noise, advantage)
            baseline_reward = 0.9 * baseline_reward + 0.1 * episode_reward

            if episode_reward > best_reward:
                best_reward = episode_reward
                agent.best_weights = [row[:] for row in agent.weights]

            elapsed_h = (time.time() - start_time) / 3600.0
            if episode % 5 == 0 or episode == 1:
                print(
                    f"[{elapsed_h:5.2f}h / {hours:.1f}h] Ep {episode:05d} | "
                    f"Scenario: {scenario:<18} | Steps: {total_steps:07d} | "
                    f"Reward: {episode_reward:7.2f} | Avg: {baseline_reward:7.2f} | Best: {best_reward:7.2f}"
                )

            if episode % 50 == 0:
                with open("wcos_learned_policy.json", "w") as f:
                    json.dump(
                        {
                            "session_id": env.client.session_id,
                            "episodes_completed": episode,
                            "total_steps": total_steps,
                            "elapsed_hours": round(elapsed_h, 3),
                            "baseline_reward": round(baseline_reward, 3),
                            "best_reward": round(best_reward, 3),
                            "best_weights": agent.best_weights,
                        },
                        f,
                        indent=2,
                    )

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user. Saving learned policy...")
    finally:
        try:
            env.client.stop_simulation()
        except Exception:
            pass
        print(f"=== Training finished | Episodes: {episode} | Best Reward: {best_reward:.2f} ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-hour WCOS headless RL policy training")
    parser.add_argument("--hours", type=float, default=7.0, help="Training duration in hours (default: 7.0)")
    args = parser.parse_args()
    run_long_pretraining(hours=args.hours)
