# adas_fusion

Prototype ADAS (Advanced Driver Assistance System) stack running in CARLA:
lane keeping, adaptive cruise control (ACC), automatic emergency braking
(AEB), and camera+LiDAR fused obstacle detection with an automatic
lane-change state machine.

## Requirements

- CARLA 0.9.15 server running (`localhost:2000` by default)
- Python 3.7, conda env `carla37` (`~/miniconda3/envs/carla37`)
- `ultralytics` (YOLOv8n) + CUDA-enabled `torch` for camera/LiDAR fusion
  (optional — falls back to pure-geometric LiDAR clustering if unavailable)

## Running

```bash
conda activate carla37
python main.py
```

Controls (`MANUAL_LKA` mode): `W/S/A/D` to drive, `M` to toggle between
`AUTO` (full ADAS stack) and `MANUAL_LKA` (manual driving with lane-keep
assist steering override).

## Architecture

```
main.py                    # game loop, spawning, camera/HUD rendering
config.py                  # static constants (host, blueprint, camera intrinsics, FPS)

perception/
  waypoint_lane.py          # WaypointLane: lateral/heading error, lane geometry, junction-safe waypoint chain
  lidar_cluster.py          # LidarCluster: front-obstacle/side-lane detection, camera-fused vehicle mask
  vehicle_detector.py        # VehicleDetector: background-thread YOLOv8n inference

sensors/
  lidar.py                  # LidarSensor wrapper

control/
  stanley.py                 # StanleyController: lateral steering control
  acc_planner.py              # ACCPlanner: CRUISE/FOLLOW/AEB/CAUTION throttle-brake planner
  mode_manager.py             # ModeManager: AUTO/MANUAL_LKA + lane-change state machine
```

### Perception

- `WaypointLane` computes lateral/heading error against the CARLA map's
  nearest-lane waypoint, and exposes a short lookahead waypoint chain
  (`get_debug_waypoints`) used both for the camera overlay and as the
  curve-aware corridor reference for `LidarCluster`.
- `LidarCluster` clusters raw LiDAR points into a front `path` corridor
  (matched to the vehicle's real half-width) and left/right side-lane
  bands, optionally gated by a YOLOv8n vehicle mask (`VehicleDetector`) so
  static clutter (curbs, medians, fences) isn't treated as an obstacle.

### Control

- `ACCPlanner` is a pure throttle/brake planner: `CRUISE` (target speed),
  `FOLLOW` (TTC/closing-speed-aware gradual braking, with hysteresis at
  the FOLLOW boundary), `AEB` (instant full brake, never smoothed), and
  `CAUTION` (slow down through a tight-but-passable gap). It has no
  awareness of lane changes.
- `ModeManager` owns the `AUTO`/`MANUAL_LKA` toggle and, within `AUTO`, an
  explicit lane-change state machine (`DRIVE_STATE_NORMAL` /
  `DRIVE_STATE_LANE_CHANGE`) that takes over steering and throttle during
  a maneuver while leaving `ACCPlanner`'s `AEB` output as an unconditional
  override.

## Notes

- No walker/pedestrian spawning — vehicles-only traffic.
- `models/lane.onnx` is excluded from git (unused by the current
  ground-truth-map-based `WaypointLane`, and over GitHub's file size limit).
