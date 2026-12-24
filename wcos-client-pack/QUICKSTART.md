# WCOS Cloud Simulation API - Developer Quickstart Guide

Welcome to **WCOS (World Core OS)** by **Verge Dynamics** - a 24/7 cloud simulation sandbox for training autonomous driving policies and crisis-response agents without heavy local 3D engine setup.

## 1. Architecture & Guarantees
- **24/7 Cloud Physics Engine:** `https://verge-9h1f.onrender.com/api/v1`
- **Interactive Swagger Docs:** `https://verge-9h1f.onrender.com/docs`
- **Zero Queue Blocking:** Every `(X-API-Key, X-Session-ID)` pair runs inside its own isolated physics environment in cloud memory.
- **Long-Horizon Training (7-10+ Hours):** Your neural network runs on **your local GPU/CPU**, while WCOS streams lightweight telemetry over HTTPS.

## 2. Quick Setup (2 Minutes)
1. Extract `wcos-client-pack.zip` into your project folder.
2. Install the required dependency: `pip install requests`
3. Set your personal API key in `quickstart_example.py` or `WCOS_API_KEY` environment variable.
4. Run the verification script: `python quickstart_example.py`

## 3. Core WCOSClient Methods
- `client.reset()` - resets your isolated world for a new episode.
- `client.send_control(throttle, steer, brake)` - sends validated controls (`throttle` `[0,1]`, `steer` `[-1,1]`, `brake` `[0,1]`).
- `client.get_telemetry()` - returns speed, closest obstacle distance, and traffic metrics.
- `client.trigger_crisis(crisis_type)` - injects edge-case events (`road_blockage`, `sudden_pedestrian`, `signal_failure`, `storm_surge`).
- `client.get_world_state()` - fetches active sector state.
- `client.export_dataset(fmt="csv")` - exports logged episode telemetry (`csv` or `json`).
