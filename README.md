# Loosely-Coupled GPS/IMU Localization with an Error-State Kalman Filter (CARLA)

Vehicle localization by **loosely-coupled fusion of GPS and IMU** using a
15-state **Error-State Kalman Filter (ESKF)**, evaluated on data collected from
the [CARLA](https://carla.org/) simulator (Town10HD, 20 Hz, ~25 s).

> **Scope, stated honestly:** the filter fuses **GPS position + IMU only**
> (loosely-coupled — it consumes the *solved* GPS position, not raw
> pseudoranges). LiDAR is collected but **not yet fused** (see
> [LiDAR](#lidar)).

---

## Results (2-D position RMSE vs ground truth)

Offline run over `sensor_data.csv` (500 frames, GPS update every frame at 20 Hz):

| Estimator | RMSE |
|---|---|
| GPS-only (raw, projected) | **4.34 m** |
| Dead-reckoning (IMU predict-only) | **5.25 m** |
| **ESKF fusion (GPS + IMU)** | **1.61 m** |

ESKF improves on raw GPS by ~2.7×. The matching plot is
[`eskf_analysis.png`](eskf_analysis.png).

### GPS-outage experiment — the key demonstration

A 7.5 s GPS outage is simulated mid-run (frames 150–300). This is where fusion
earns its keep:

| RMSE [m] | Normal | During outage | Overall |
|---|---|---|---|
| GPS-only (frozen at last fix) | 4.34 | **43.61** (peak 76 m) | 24.16 |
| Dead-reckoning | 4.31 | 6.98 | 5.25 |
| **ESKF fusion** | **1.56** | 10.67 (peak 19.6 m) | 5.99 |

When GPS dies, a non-fusion receiver freezes and accumulates **76 m** of error.
The ESKF coasts on IMU and stays within ~20 m, then **snaps back from 19.6 m to
2.1 m within 1 second** of GPS returning — neither GPS-only (frozen) nor
dead-reckoning (drifts forever) can recover. Plot: [`eskf_outage.png`](eskf_outage.png).

---

## Main files

| File | Purpose |
|---|---|
| [`collect_data.py`](collect_data.py) | **Phase 1** — drive an autopilot vehicle in CARLA (synchronous, 20 Hz) and log GNSS + IMU + LiDAR + ground truth to `sensor_data.csv`, `lidar/*.npy`, `metadata.json`. |
| [`eskf.py`](eskf.py) | The 15-state ESKF (`p, v, dθ, b_a, b_g`), Hamilton-quaternion math, and the CARLA left-hand → right-hand data loader. Imported by everything below. |
| [`phase2_baseline.py`](phase2_baseline.py) | **Phase 2** — simple baselines: GPS-only projection vs 2-D dead-reckoning, RMSE + plot. |
| [`phase3_eskf.py`](phase3_eskf.py) | **Phase 3** — full GPS+IMU ESKF vs GPS-only vs dead-reckoning, with 95% covariance ellipses. Produces `eskf_analysis.png`. |
| [`phase3_outage.py`](phase3_outage.py) | **Phase 3b** — GPS-outage experiment (frames 150–300). Produces `eskf_outage.png` and the per-phase RMSE table above. |
| [`live_demo.py`](live_demo.py) | Real-time ESKF inside CARLA: GPS update at 5 Hz, draws GT / GPS / ESKF trails in CARLA **and** a separate 400×400 pygame **bird's-eye ADAS view** (north-up, 1 px = 0.5 m, rotating vehicle icon, scrolling map, HUD with speed / RMSE / frame / GPS link status). Optional simulated GPS outage (`ENABLE_OUTAGE`). Writes `demo_data.csv`. Falls back to CARLA-only if pygame is missing. |
| [`test_predict.py`](test_predict.py) | Sanity test: ESKF predict-only (3-D dead-reckoning) with assertion gates. |
| [`test_update.py`](test_update.py) | Sanity test: full predict + GPS update loop with assertion gates. |

---

## Setup

The offline analysis (phases 2, 3, 3b, tests) needs only **numpy** and
**matplotlib**. The CARLA scripts (`collect_data.py`, `live_demo.py`) also need
the **`carla`** Python package and a running CARLA server.

```bash
conda activate carla312       # Python 3.12 env used for this project
pip install numpy matplotlib  # carla scripts also: pip install carla==0.9.16 pygame
```

## How to run

**Phase 1 — collect data** (requires CARLA server running on `localhost:2000`):

```bash
python collect_data.py
```

**Phases 2 / 3 / 3b — offline analysis** (use the committed `sensor_data.csv`,
no CARLA needed):

```bash
python phase2_baseline.py     # -> trajectory_analysis.png
python phase3_eskf.py         # -> eskf_analysis.png
python phase3_outage.py       # -> eskf_outage.png  + per-phase RMSE table
```

**Tests:**

```bash
python test_predict.py
python test_update.py
```

**Live demo** (requires CARLA running with a window, not `-RenderOffscreen`):

```bash
# 1. Start CARLA at a low resolution to keep GPU load light:
CarlaUE4.exe -ResX=800 -ResY=600 -quality-level=Low   # Windows
# ./CarlaUE4.sh -ResX=800 -ResY=600 -quality-level=Low # Linux

# 2. Run the demo (1000 frames, paced to real time ~= 50 s):
python live_demo.py           # -> demo_data.csv
```

The demo runs ~50 s of wall-clock time (`REALTIME = True` paces it to ~1×),
with the vehicle driving 50 % below the speed limit so the camera-follow view
is easy to read. A GPS outage is simulated at frames 450–600 (`ENABLE_OUTAGE`).

---

## LiDAR

`collect_data.py` records a 32-channel LiDAR point cloud per frame to
`lidar/<frame>.npy` (`Nx4`, XYZ-intensity). **These scans are not used by the
current filter** — fusion is GPS + IMU only.

**Future work:** add a LiDAR measurement (scan-matching such as ICP/NDT, or
LiDAR odometry) as a third update to the ESKF, turning this into true
three-sensor fusion and providing position correction during GPS outages.

---

## Conventions

CARLA/UE4 is **left-handed** (X forward, Y right, Z up; yaw clockwise-positive).
The ESKF is **right-handed** (Hamilton quaternions, CCW-positive yaw, following
Solà 2017). `eskf.load_carla_data` converts between them (mirror through Y);
plots negate Y again to display in UE4 coordinates. See `metadata.json` and the
header comments in `eskf.py` for the exact sign rules.
