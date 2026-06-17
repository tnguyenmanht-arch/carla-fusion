#!/usr/bin/env python
"""
Phase 2: Baseline trajectory comparison.
  - GPS-only  : equirectangular projection via geo_reference
  - Dead-reckoning: double-integrate IMU accel, heading from gyro_z
  - Ground truth: gt_x / gt_y from CSV
Outputs:
  trajectory_analysis.png  -- trajectory + per-frame error plots
  RMSE printed to console
"""

import csv
import json
import math
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')          # no display needed; remove if you want a window
import matplotlib.pyplot as plt

CSV_FILE  = 'sensor_data.csv'
META_FILE = 'metadata.json'
OUT_PNG   = 'trajectory_analysis.png'

# metres per degree (WGS-84 approximation near equator)
R_LAT = 110540.0   # latitude:  1 deg ≈ 110 540 m
R_LON = 111320.0   # longitude: 1 deg ≈ 111 320 m (scaled by cos(lat) at reference)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_csv(path):
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        sys.exit(f'ERROR: {path} is empty.')
    def col(name):
        return np.array([float(r[name]) for r in rows])
    return {k: col(k) for k in rows[0].keys()}


def load_meta(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# GPS → metres (equirectangular, UE4-aligned)
# ---------------------------------------------------------------------------
# Assumption: UE4 X ≈ East, UE4 Y ≈ South (left-hand system).
# Therefore:
#   gps_x = Δlon * cos(ref_lat) * R_LON      (east  → +X)
#   gps_y = -Δlat * R_LAT                    (north → −Y, because UE4 Y is southward)
# If the resulting GPS and GT trajectories are mirrored, negate gps_y.

def gps_to_metres(lat, lon, ref_lat, ref_lon):
    gps_x = (lon - ref_lon) * math.cos(math.radians(ref_lat)) * R_LON
    gps_y = (lat - ref_lat) * R_LAT   # positive: UE4 Y aligns with +lat on this map
    return np.asarray(gps_x), np.asarray(gps_y)


# ---------------------------------------------------------------------------
# Dead-reckoning: pure IMU integration
# ---------------------------------------------------------------------------
# State: position (x, y), velocity (vx, vy), heading (rad, CW positive in UE4).
# Initialisation:
#   pos_0   = (gt_x[0], gt_y[0])   — seed from GT; can't measure position from IMU alone
#   vel_0   = (0, 0)               — unknown; assume stationary at t=0
#   head_0  = radians(gt_yaw[0])   — seed from GT; can't measure absolute heading from IMU alone
# Body→world rotation (UE4 left-hand, CW positive yaw θ):
#   ax_w = cos θ * ax_body − sin θ * ay_body
#   ay_w = sin θ * ax_body + cos θ * ay_body
# (standard 2-D rotation matrix with angle measured CW from +X towards +Y)

def dead_reckoning(data, dt):
    n = len(data['frame'])
    dr_x = np.empty(n)
    dr_y = np.empty(n)

    dr_x[0] = data['gt_x'][0]
    dr_y[0] = data['gt_y'][0]
    vx, vy  = 0.0, 0.0
    heading = math.radians(data['gt_yaw'][0])   # CW, radians

    ax_arr = data['accel_x']
    ay_arr = data['accel_y']
    gz_arr = data['gyro_z']   # rad/s, CW positive

    for i in range(1, n):
        ax = ax_arr[i - 1]
        ay = ay_arr[i - 1]
        gz = gz_arr[i - 1]

        # Rotate body acceleration to world frame
        cos_h = math.cos(heading)
        sin_h = math.sin(heading)
        ax_w = cos_h * ax - sin_h * ay
        ay_w = sin_h * ax + cos_h * ay

        # Update heading (Euler)
        heading += gz * dt

        # Integrate velocity then position (Euler)
        vx += ax_w * dt
        vy += ay_w * dt
        dr_x[i] = dr_x[i - 1] + vx * dt
        dr_y[i] = dr_y[i - 1] + vy * dt

    return dr_x, dr_y


# ---------------------------------------------------------------------------
# RMSE (2-D, metres)
# ---------------------------------------------------------------------------

def rmse_2d(px, py, ref_x, ref_y):
    return float(np.sqrt(np.mean((px - ref_x) ** 2 + (py - ref_y) ** 2)))


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def make_plot(gt_x, gt_y, gps_x, gps_y, dr_x, dr_y,
              gps_err, dr_err, gps_rmse, dr_rmse, n_frames, dt, out):

    fig, (ax_traj, ax_err) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f'Phase 2 Baseline — {n_frames} frames × {dt}s = {n_frames * dt:.1f}s',
        fontsize=13)

    # -- Trajectory ----------------------------------------------------------
    ax_traj.plot(gt_x,  gt_y,  color='green',  lw=1.5, label='Ground truth')
    ax_traj.plot(gps_x, gps_y, color='royalblue', lw=1.0, alpha=0.8,
                 label=f'GPS-only  (RMSE={gps_rmse:.2f} m)')
    ax_traj.plot(dr_x,  dr_y,  color='crimson', lw=1.0, alpha=0.8,
                 label=f'Dead-reckoning  (RMSE={dr_rmse:.2f} m)')

    # Start / end markers
    for px, py, col in [(gt_x, gt_y, 'green'),
                        (gps_x, gps_y, 'royalblue'),
                        (dr_x, dr_y, 'crimson')]:
        ax_traj.plot(px[0],  py[0],  'o', color=col, ms=6)
        ax_traj.plot(px[-1], py[-1], 's', color=col, ms=6)

    ax_traj.set_xlabel('X  [m, UE4 East]')
    ax_traj.set_ylabel('Y  [m, UE4 South]')
    ax_traj.set_title('Trajectory (o=start, □=end)')
    ax_traj.legend(fontsize=9)
    ax_traj.set_aspect('equal')
    ax_traj.grid(True, alpha=0.3)

    # -- Error over time -----------------------------------------------------
    frames = np.arange(n_frames)
    ax_err.plot(frames, gps_err, color='royalblue', lw=1.0, label='GPS error')
    ax_err.plot(frames, dr_err,  color='crimson',   lw=1.0, label='DR error')
    ax_err.set_xlabel('Frame')
    ax_err.set_ylabel('Position error  [m]')
    ax_err.set_title('Per-frame 2-D position error')
    ax_err.legend(fontsize=9)
    ax_err.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Plot saved -> {out}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f'Loading {CSV_FILE} ...')
    data = load_csv(CSV_FILE)
    meta = load_meta(META_FILE)

    dt      = meta['fixed_delta_seconds']
    ref_lat = meta['geo_reference']['lat']
    ref_lon = meta['geo_reference']['lon']
    n       = len(data['frame'])
    print(f'  {n} frames, map={meta["map"]}, dt={dt}s')

    # GPS → metres
    gps_x, gps_y = gps_to_metres(data['gps_lat'], data['gps_lon'],
                                  ref_lat, ref_lon)

    gt_x = data['gt_x']
    gt_y = data['gt_y']

    # --- DEBUG: frame-0 sanity check ----------------------------------------
    lat0 = data['gps_lat'][0]
    lon0 = data['gps_lon'][0]
    print('=== DEBUG frame 0 ===')
    print(f'  geo_reference (UE4 origin):  lat={ref_lat:.8f}  lon={ref_lon:.8f}')
    print(f'  raw GPS[0]:                  lat={lat0:.8f}  lon={lon0:.8f}')
    print(f'  dlat = {lat0 - ref_lat:.8f} deg  -> dlat * R_LAT = {(lat0 - ref_lat) * R_LAT:.3f} m')
    print(f'  dlon = {lon0 - ref_lon:.8f} deg  -> dlon * cos(ref_lat) * R_LON = '
          f'{(lon0 - ref_lon) * math.cos(math.radians(ref_lat)) * R_LON:.3f} m')
    print(f'  gps_x[0] = {gps_x[0]:.3f} m   gps_y[0] = {gps_y[0]:.3f} m')
    print(f'   gt_x[0] = {gt_x[0]:.3f} m    gt_y[0] = {gt_y[0]:.3f} m')
    print(f'  offset   = ({gps_x[0]-gt_x[0]:.3f}, {gps_y[0]-gt_y[0]:.3f}) m  '
          f'|offset| = {math.hypot(gps_x[0]-gt_x[0], gps_y[0]-gt_y[0]):.3f} m')
    print('=====================')
    print()

    # Dead-reckoning
    dr_x, dr_y = dead_reckoning(data, dt)

    # Per-frame errors
    gps_err = np.sqrt((gps_x - gt_x) ** 2 + (gps_y - gt_y) ** 2)
    dr_err  = np.sqrt((dr_x  - gt_x) ** 2 + (dr_y  - gt_y) ** 2)

    # RMSE
    gps_rmse = rmse_2d(gps_x, gps_y, gt_x, gt_y)
    dr_rmse  = rmse_2d(dr_x,  dr_y,  gt_x, gt_y)

    print()
    print('=== RMSE results ===')
    print(f'  GPS-only       : {gps_rmse:.3f} m')
    print(f'  Dead-reckoning : {dr_rmse:.3f} m')
    print(f'  DR / GPS ratio : {dr_rmse / gps_rmse:.1f}x worse')
    print()
    print(f'  GPS  max error : {gps_err.max():.3f} m  (frame {gps_err.argmax()})')
    print(f'  DR   max error : {dr_err.max():.3f} m  (frame {dr_err.argmax()})')
    print()

    make_plot(gt_x, gt_y, gps_x, gps_y, dr_x, dr_y,
              gps_err, dr_err, gps_rmse, dr_rmse, n, dt, OUT_PNG)


if __name__ == '__main__':
    main()
