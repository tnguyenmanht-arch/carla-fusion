#!/usr/bin/env python
"""
Phase 3: ESKF GPS+IMU fusion -- full comparison.
Runs three estimators over sensor_data.csv:
  1. GPS-only      (raw projected measurements)
  2. Dead-reckoning (ESKF predict-only, no update)
  3. ESKF           (predict + GPS update every frame)
Outputs:
  eskf_analysis.png -- trajectory (with 95% uncertainty ellipses) + error plot
  RMSE table printed to console
Plot is drawn in UE4 coordinates (y negated back) to match phase 2.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from eskf import ESKF, load_carla_data, quat_from_yaw

OUT_PNG = 'eskf_analysis.png'
ELLIPSE_FRAMES = [0, 50, 150, 300, 499]   # where to draw 95% ellipses
CHI2_95_2DOF = 5.991


def run_filter(data, with_update):
    meta = data['meta']
    n, dt, gt = data['n'], data['dt'], data['gt_p']
    if with_update:
        p0 = np.array([data['gps'][0, 0], data['gps'][0, 1], gt[0, 2]])
    else:
        p0 = gt[0]      # DR gets GT seed (same as phase 2 baseline)
    f = ESKF(
        p0=p0, v0=np.zeros(3), q0=quat_from_yaw(data['gt_yaw'][0]), dt=dt,
        sigma_accel=meta['noise']['imu_accel_stddev_mps2'],
        sigma_gyro=meta['noise']['imu_gyro_stddev_rads'],
        gps_sigma=3.0,
    )
    traj = np.empty((n, 2))
    covs = np.empty((n, 2, 2))
    traj[0] = f.p[:2]
    covs[0] = f.P[:2, :2]
    for k in range(1, n):
        f.predict(data['accel'][k-1], data['gyro'][k-1])
        if with_update:
            f.update_gps(data['gps'][k])
        traj[k] = f.p[:2]
        covs[k] = f.P[:2, :2]
    return traj, covs


def to_ue4(xy):
    """Right-handed -> UE4 plotting frame (negate y)."""
    out = xy.copy()
    out[:, 1] = -out[:, 1]
    return out


def cov_to_ue4(c):
    """Mirror covariance through y: flips sign of off-diagonal terms."""
    S = np.diag([1.0, -1.0])
    return S @ c @ S


def draw_ellipse(ax, centre, cov, color):
    """95% confidence ellipse from 2x2 covariance."""
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w, h = 2 * np.sqrt(CHI2_95_2DOF * vals)
    ax.add_patch(Ellipse(centre, w, h, angle=angle,
                         facecolor='none', edgecolor=color, lw=1.2, alpha=0.9))


def main():
    data = load_carla_data('sensor_data.csv', 'metadata.json')
    n, dt = data['n'], data['dt']
    gt = to_ue4(data['gt_p'][:, :2])
    gps = to_ue4(data['gps'])

    dr_traj, _ = run_filter(data, with_update=False)
    kf_traj, kf_covs = run_filter(data, with_update=True)
    dr = to_ue4(dr_traj)
    kf = to_ue4(kf_traj)

    def err(est):
        return np.hypot(est[:, 0] - gt[:, 0], est[:, 1] - gt[:, 1])

    gps_err, dr_err, kf_err = err(gps), err(dr), err(kf)
    rmse = lambda e: float(np.sqrt(np.mean(e**2)))
    gps_rmse, dr_rmse, kf_rmse = rmse(gps_err), rmse(dr_err), rmse(kf_err)

    print('=== RMSE (2-D position, vs ground truth) ===')
    print(f'  GPS-only       : {gps_rmse:6.3f} m')
    print(f'  Dead-reckoning : {dr_rmse:6.3f} m')
    print(f'  ESKF fusion    : {kf_rmse:6.3f} m')
    print(f'  improvement    : {gps_rmse/kf_rmse:.1f}x vs GPS, {dr_rmse/kf_rmse:.1f}x vs DR')

    # -- Figure ---------------------------------------------------------------
    fig, (ax_t, ax_e) = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle(f'Phase 3 ESKF -- {n} frames x {dt}s, GPS sigma=3 m', fontsize=13)

    ax_t.plot(gt[:, 0],  gt[:, 1],  color='green',     lw=1.8, label='Ground truth')
    ax_t.plot(gps[:, 0], gps[:, 1], color='royalblue', lw=0.7, alpha=0.55,
              label=f'GPS-only (RMSE={gps_rmse:.2f} m)')
    ax_t.plot(dr[:, 0],  dr[:, 1],  color='crimson',   lw=1.2, alpha=0.8,
              label=f'Dead-reckoning (RMSE={dr_rmse:.2f} m)')
    ax_t.plot(kf[:, 0],  kf[:, 1],  color='darkorange', lw=1.6,
              label=f'ESKF (RMSE={kf_rmse:.2f} m)')

    # 95% uncertainty ellipses on the ESKF track
    for fr in ELLIPSE_FRAMES:
        draw_ellipse(ax_t, kf[fr], cov_to_ue4(kf_covs[fr]), 'darkorange')
        ax_t.annotate(f'{fr}', kf[fr], fontsize=8, color='darkorange',
                      xytext=(4, 4), textcoords='offset points')

    ax_t.plot(gt[0, 0], gt[0, 1], 'o', color='green', ms=8)
    ax_t.plot(gt[-1, 0], gt[-1, 1], 's', color='green', ms=8)
    ax_t.set_xlabel('X [m, UE4]')
    ax_t.set_ylabel('Y [m, UE4]')
    ax_t.set_title('Trajectory (ellipses: ESKF 95% position confidence)')
    ax_t.legend(fontsize=9)
    ax_t.set_aspect('equal')
    ax_t.grid(True, alpha=0.3)

    frames = np.arange(n)
    ax_e.plot(frames, gps_err, color='royalblue', lw=0.7, alpha=0.6, label='GPS error')
    ax_e.plot(frames, dr_err,  color='crimson',   lw=1.0, label='DR error')
    ax_e.plot(frames, kf_err,  color='darkorange', lw=1.2, label='ESKF error')
    ax_e.set_xlabel('Frame')
    ax_e.set_ylabel('Position error [m]')
    ax_e.set_title('Per-frame 2-D error')
    ax_e.legend(fontsize=9)
    ax_e.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\nPlot saved -> {OUT_PNG}')


if __name__ == '__main__':
    main()
