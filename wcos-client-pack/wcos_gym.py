import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from wcos_sdk import WCOSEnv, WCOSAction


class WCOSGymEnv(gym.Env):
    """Gymnasium / Stable-Baselines3 wrapper around the existing WCOSEnv."""

    metadata = {"render_modes": ["headless"]}

    def __init__(
        self,
        base_url: str = os.getenv("WCOS_API_URL", "https://verge-9h1f.onrender.com"),
        api_key: str = os.getenv("WCOS_API_KEY", "your-alpha-api-key"),
        scenario: str = "sudden_pedestrian",
        max_steps: int = 500,
    ):
        super().__init__()
        self.env = WCOSEnv(base_url=base_url, api_key=api_key, step_delay=0.02)
        self.scenario = scenario
        self.max_steps = max_steps
        self._step_count = 0
        self._started = False

        # [speed, obstacle_dist, vehicles, nearby_actors, closest_dist, lane_offset, route_angle, crashed]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0, -10.0, -180.0, 0.0], dtype=np.float32),
            high=np.array([250.0, 500.0, 200.0, 200.0, 500.0, 10.0, 180.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        # [throttle, steer, brake]
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _to_array(self, obs) -> np.ndarray:
        closest = (
            obs.closest_actor_distance_m
            if obs.closest_actor_distance_m is not None
            else obs.distance_to_closest_obstacle_m
        )
        return np.array(
            [
                obs.ego_speed_kmh,
                obs.distance_to_closest_obstacle_m,
                obs.vehicle_count,
                obs.nearby_actor_count,
                closest,
                obs.lane_offset,
                obs.route_angle,
                1.0 if obs.crashed else 0.0,
            ],
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.env.reset(
            scenario=self.scenario,
            start_simulation=not self._started,
            sim_config={"map": "Town01", "weather": "Clear", "vehicles": 15, "agent": "external_api"},
        )
        self._started = True
        self._step_count = 0
        return self._to_array(obs), {"scenario": obs.active_scenario}

    def step(self, action):
        act = WCOSAction(
            throttle=float(np.clip(action[0], 0.0, 1.0)),
            steer=float(np.clip(action[1], -1.0, 1.0)),
            brake=float(np.clip(action[2], 0.0, 1.0)),
        )
        obs, reward, done, info = self.env.step(act)
        self._step_count += 1

        terminated = bool(obs.crashed)
        truncated = self._step_count >= self.max_steps
        return self._to_array(obs), float(reward), terminated, truncated, info

    def close(self):
        try:
            self.env.client.stop_simulation()
        except Exception:
            pass
