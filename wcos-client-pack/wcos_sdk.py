"""
WCOS // Core Engine - Python SDK (Multi-Tenant Gateway)
Developer-friendly SDK for external AI models and engineering teams to perceive
the environment and control agents in the WCOS CARLA simulation.

Requirements: pip install requests

Usage:
    from wcos_sdk import WCOSClient, WCOSEnv, WCOSAction

    client = WCOSClient(base_url="http://localhost:8001/api/v1", api_key="wcos-dev-team-001")
    client.start_simulation(map="Town01", weather="Clear", vehicles=10, agent="autopilot")
    world = client.get_world_state()
    client.send_control(throttle=0.5, steer=-0.1, brake=0.0)
    client.stop_simulation()

    env = WCOSEnv(base_url="http://localhost:8001/api/v1", api_key="wcos-dev-team-001")
    obs = env.reset()
"""

from __future__ import annotations

import json
import time
import uuid
import uuid

SDK_VERSION = "0.1.0"
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


# ===========================================================================
# SDK Errors (clean messages for common HTTP statuses)
# ===========================================================================

class WCOSError(Exception):
    """Base SDK error."""


class WCOSUnauthorized(WCOSError):
    """401 - invalid, missing, or inactive API key."""


class WCOSForbidden(WCOSError):
    """403 - the key's role is not permitted on this endpoint."""


class WCOSSessionBusy(WCOSError):
    """423 - the single-GPU session is locked by another team (or no session is active)."""


class WCOSRateLimited(WCOSError):
    """429 - per-key rate limit (60 req/sec) exceeded."""


def _raise_for_status(r: requests.Response) -> None:
    """Map common gateway statuses to clear SDK exceptions."""
    try:
        detail = r.json().get("detail", "") if r.headers.get("content-type", "").startswith("application/json") else ""
    except Exception:
        detail = ""
    msg = detail or r.text or f"HTTP {r.status_code}"
    if r.status_code == 401:
        raise WCOSUnauthorized(f"401 Unauthorized: {msg}")
    if r.status_code == 403:
        raise WCOSForbidden(f"403 Forbidden: {msg}")
    if r.status_code == 423:
        raise WCOSSessionBusy(f"423 Session Busy: {msg}")
    if r.status_code == 429:
        raise WCOSRateLimited(f"429 Rate Limited: {msg}")
    r.raise_for_status()


# ===========================================================================
# SDK Client
# ===========================================================================

class WCOSClient:
    """
    Thin HTTP client for the WCOS REST API.

    Args:
        base_url: Base URL of the WCOS API (default: http://localhost:8001/api/v1)
        api_key: API key for authentication (default: wcos-dev-team-001)
        timeout: Request timeout in seconds (default: 5)
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8001/api/v1",
        api_key: str = "wcos-dev-team-001",
        timeout: float = 5.0,
        step_delay: float = 0.05,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.session_id = f"sess-{uuid.uuid4().hex[:10]}"
        self.session_id = f"sess-{uuid.uuid4().hex[:10]}"
        self.timeout = timeout
        self._headers = {"X-API-Key": api_key, "X-Session-ID": getattr(self, "session_id", "sess-default"), "X-SDK-Version": SDK_VERSION}

    def _request(self, method: str, path: str, params: Optional[Dict] = None, json: Optional[Dict] = None) -> Dict:
        r = requests.request(
            method, f"{self.base_url}{path}", headers=self._headers, params=params, json=json, timeout=self.timeout
        )
        _raise_for_status(r)
        if not r.content:
            return {}
        return r.json()

    def _get(self, path: str, params: Optional[Dict] = None) -> Dict:
        return self._request("GET", path, params=params)

    def _post(self, path: str, params: Optional[Dict] = None, json: Optional[Dict] = None) -> Dict:
        return self._request("POST", path, params=params, json=json)

    # ------------------------------------------------------------------
    # System
    # ------------------------------------------------------------------

    def get_health(self) -> Dict:
        """Get server status, active map, weather, CARLA connectivity."""
        return self._get("/health")

    def get_session_lock(self) -> Dict:
        """Get the current single-GPU session lock state."""
        return self._get("/session/lock")

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------

    def get_telemetry(self) -> Dict:
        """Get latest live telemetry (ego speed, obstacle distance, etc.)."""
        return self._get("/telemetry")

    # ------------------------------------------------------------------
    # World State
    # ------------------------------------------------------------------

    def get_world_state(self) -> Dict:
        """
        Get rich world state around the hero vehicle.

        Returns dict with keys:
            ego: {x, y, z, yaw, speed_kmh, lane_id, is_junction}
            nearby_actors: [{id, type, relative_x, relative_y, distance_m, speed_kmh, yaw}]
            traffic_light: {state, distance_m}
            environment: {map, weather, active_scenario}
        """
        return self._get("/world")


    # ------------------------------------------------------------------
    # Simulation lifecycle
    # ------------------------------------------------------------------

    def start_simulation(
        self,
        map: str = "Town01",
        weather: str = "Clear",
        vehicles: int = 10,
        agent: str = "autopilot",
    ) -> Dict:
        """Start a simulation and acquire the session lock for this key's team."""
        return self._post(
            "/simulation/start",
            json={"map": map, "weather": weather, "vehicles": vehicles, "agent": agent},
        )

    def stop_simulation(self) -> Dict:
        """Stop the simulation and release the session lock."""
        return self._post("/simulation/stop")

    # ------------------------------------------------------------------
    # Crisis
    # ------------------------------------------------------------------

    def trigger_crisis(self, scenario: str) -> Dict:
        """Trigger a crisis scenario. scenario: road_blockage, sudden_pedestrian, signal_failure, storm_surge, stop."""
        return self._post(f"/crisis?scenario={scenario}")

    def reset(self) -> Dict:
        """Reset the simulation: clear all crisis actors and restore original weather."""
        return self._post("/reset")

    def reset_episode(self) -> Dict:
        """Reset the simulation episode: teleport hero to start and clear crisis actors."""
        return self._post("/reset")

    # ------------------------------------------------------------------
    # Agent Control
    # ------------------------------------------------------------------

    def send_control(self, throttle: float, steer: float, brake: float) -> Dict:
        """Send driving commands to the hero vehicle (external_api mode)."""
        return self._post(
            "/agent/control",
            params={"throttle": throttle, "steer": steer, "brake": brake},
        )

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    def export_dataset(self, fmt: str = "json") -> Any:
        """Export recorded telemetry log as JSON or CSV."""
        return self._get(f"/dataset/export?format={fmt}")



# ===========================================================================
# Gymnasium-style Environment Wrapper
# ===========================================================================

@dataclass
class WCOSAction:
    """Action space for WCOSEnv."""
    throttle: float = 0.0
    steer: float = 0.0
    brake: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {"throttle": self.throttle, "steer": self.steer, "brake": self.brake}


@dataclass
class WCOSObservation:
    """Observation returned by WCOSEnv step/reset."""
    ego_speed_kmh: float
    distance_to_closest_obstacle_m: float
    vehicle_count: int
    weather: str
    active_scenario: str
    nearby_actor_count: int
    closest_actor_distance_m: Optional[float] = None
    traffic_light_state: str = "None"
    crashed: bool = False
    lane_offset: float = 0.0
    route_angle: float = 0.0
    raw: Dict = field(default_factory=dict)


class WCOSEnv:
    """
    Gymnasium-style environment wrapper for WCOS.

    Provides a simple reset()/step() interface for reinforcement learning
    and agent development.

    Example:
        env = WCOSEnv(base_url="http://localhost:8001/api/v1", api_key="wcos-dev-team-001")
        obs = env.reset(start_simulation=True, sim_config={"map": "Town01", "vehicles": 10})
        while True:
            action = WCOSAction(throttle=0.5, steer=0.0, brake=0.0)
            obs, reward, done, info = env.step(action)
            if done:
                break
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8001/api/v1",
        api_key: str = "wcos-dev-team-001",
        timeout: float = 5.0,
        step_delay: float = 0.05,
    ):
        self.client = WCOSClient(base_url=base_url, api_key=api_key, timeout=timeout)
        self.step_delay = step_delay
        self.observation_space = None  # placeholder for gymnasium spaces
        self.action_space = None       # placeholder for gymnasium spaces

    def reset(
        self,
        scenario: Optional[str] = None,
        start_simulation: bool = False,
        sim_config: Optional[Dict] = None,
    ) -> WCOSObservation:
        """Reset the environment. Optionally start a simulation or trigger a crisis first."""
        if start_simulation:
            self.client.start_simulation(**(sim_config or {}))
        self.client.reset_episode()
        if scenario:
            self.client.trigger_crisis(scenario)
            time.sleep(0.5)
        return self._get_obs()

    def step(self, action: WCOSAction) -> tuple[WCOSObservation, float, bool, Dict]:
        """Execute one environment step. Returns (observation, reward, done, info)."""
        self.client.send_control(action.throttle, action.steer, action.brake)
        if self.step_delay > 0:
            time.sleep(self.step_delay)
        obs = self._get_obs()

        reward = obs.ego_speed_kmh * 0.1
        if obs.closest_actor_distance_m is not None and obs.closest_actor_distance_m < 5.0:
            reward -= 5.0

        done = obs.crashed
        info = {"scenario": obs.active_scenario}
        return obs, reward, done, info

    def get_world_state(self) -> Dict:
        """Get the full rich world state dict."""
        return self.client.get_world_state()

    def _get_obs(self) -> WCOSObservation:
        tel = self.client.get_telemetry()
        world = self.client.get_world_state()

        nearby = world.get("nearby_actors", []) or []
        closest = nearby[0] if nearby else None

        return WCOSObservation(
            ego_speed_kmh=tel.get("ego_speed_kmh", 0.0),
            distance_to_closest_obstacle_m=tel.get("distance_to_closest_obstacle_m", 0.0),
            vehicle_count=tel.get("vehicle_count", 0),
            weather=tel.get("weather", "Clear"),
            active_scenario=tel.get("active_scenario", "None"),
            nearby_actor_count=len(nearby),
            closest_actor_distance_m=closest.get("distance_m") if closest else None,
            traffic_light_state=world.get("traffic_light", {}).get("state", "None"),
            crashed=world.get("ego", {}).get("collision", False),
            lane_offset=world.get("ego", {}).get("lane_offset", 0.0),
            route_angle=world.get("ego", {}).get("route_angle", 0.0),
            raw={"telemetry": tel, "world_state": world},
        )

def _request_with_retry(fn, *args, **kwargs):
    last_resp = None
    for attempt in range(4):
        try:
            resp = fn(*args, **kwargs)
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code not in (502, 503, 504):
            return resp
        last_resp = resp
        time.sleep(1.5 * (attempt + 1))
    return last_resp
