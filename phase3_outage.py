#!/usr/bin/env python
"""
Phase 3b: GPS-outage experiment -- the key demonstration of fusion value.

Reuses the already-collected sensor_data.csv (no re-collection). A GPS outage
is simulated in the middle of the run: from frame OUTAGE_START to OUTAGE_END
the GPS signal is "lost". Three estimators are compared against ground truth:

  1. GPS-only      : raw projected GPS. During the outage it FREEZES at the last
                     fix before the outage (a receiver with no fusion just holds
                     its last position), then resumes real fixes afterwards.
  2. Dead-reckoning: ESKF predict-only, never uses GPS (drifts the whole run).
  3. ESKF          : predict + GPS update at 20 Hz, EXCEPT during the outage
                     where it coasts on IMU only, then snaps back when GPS returns.

Outputs:
  eskf_outage.png  -- trajectory + per-frame error, outage window shaded grey
  RMSE table printed per phase: normal (GPS available), outage, and overall.
Plot is drawn in UE4 coordinates (y negated back) to match phase 2 / phase 3.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Patch

from eskf import ESKF, load_carla_data, quat_from_yaw

OUT_PNG = 'eskf_outage.png'

# Outage window (frame indices). dt = 0.05 s -> 150..300 = 7.5 s .. 15.0 s.
OUTAGE_START = 150
OUTAGE_END   = 300        # outage active for k in [OUTAGE_START, OUTAGE_END)

GPS_SIGMA = 3.0
CHI2_95_2DOF = 5.991
ELLIPSE_FRAMES = [149, 225, 299, 360]   # before / mid-outage / end-outage / recovered


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

def _make_filter(data, p0):
    meta = data['meta']
    return ESKF(
        p0=p0, v0=np.zeros(3),
        q0=quat_from_yaw(data['gt_yaw'][0]), dt=data['dt'],
        sigma_accel=meta['noise']['imu_accel_stddev_mps2'],
        sigma_gyro=meta['noise']['imu_gyro_stddev_rads'],
        gps_sigma=GPS_SIGMA,
    )


def run_eskf(data, outage):
    """ESKF with GPS update every frame except inside the outage window."""
    n, gt = data['n'], data['gt_p']
    o0, o1 = outage
    p0 = np.array([data['gps'][0, 0], data['gps'][0, 1], gt[0, 2]])  # seed from GPS
    f = _make_filter(data, p0)

    traj = np.empty((n, 2))
    covs = np.empty((n, 2, 2))
    traj[0] = f.p[:2]
    covs[0] = f.P[:2, :2]
    for k in range(1, n):
        f.predict(data['accel'][k - 1], data['gyro'][k - 1])
        if not (o0 <= k < o1):            # GPS unavailable during the outage
            f.update_gps(data['gps'][k])
        traj[k] = f.p[:2]
        covs[k] = f.P[:2, :2]
    return traj, covs


def run_dr(data):
    """Dead-reckoning: ESKF predict-only, seeded from GT (same as phase 2/3)."""
    n, gt = data['n'], data['gt_p']
    f = _make_filter(data, gt[0])
    traj = np.empty((n, 2))
    traj[0] = f.p[:2]
    for k in range(1, n):
        f.predict(data['accel'][k - 1], data['gyro'][k - 1])
        traj[k] = f.p[:2]
    return traj


def gps_only_with_outage(data, outage):
    """Raw GPS, frozen at the last pre-outage fix during the outage window."""
    o0, o1 = outage
    gps = data['gps'].copy()              # right-handed (x, -y_ue4)
    gps[o0:o1] = data['gps'][o0 - 1]      # hold last fix before signal loss
    return gps


# ---------------------------------------------------------------------------
# Plot helpers (shared convention with phase3_eskf.py)
# ---------------------------------------------------------------------------

def to_ue4(xy):
    out = xy.copy()
    out[:, 1] = -out[:, 1]
    return out


def cov_to_ue4(c):
    S = np.diag([1.0, -1.0])
    return S @ c @ S


def draw_ellipse(ax, centre, cov, color):
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w, h = 2 * np.sqrt(CHI2_95_2DOF * vals)
    ax.add_patch(Ellipse(centre, w, h, angle=angle,
                         facecolor='none', edgecolor=color, lw=1.2, alpha=0.9))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    data = load_carla_data('sensor_data.csv', 'metadata.json')
    n, dt = data['n'], data['dt']
    outage = (OUTAGE_START, OUTAGE_END)

    # Phase masks
    outage_mask = np.zeros(n, dtype=bool)
    outage_mask[OUTAGE_START:OUTAGE_END] = True
    normal_mask = ~outage_mask

    # Estimators (right-handed) -> UE4 for plotting/error
    gt  = to_ue4(data['gt_p'][:, :2])
    gps = to_ue4(gps_only_with_outage(data, outage))
    dr  = to_ue4(run_dr(data))
    kf_rh, kf_covs = run_eskf(data, outage)
    kf  = to_ue4(kf_rh)

    def err(est):
        return np.hypot(est[:, 0] - gt[:, 0], est[:, 1] - gt[:, 1])

    gps_err, dr_err, kf_err = err(gps), err(dr), err(kf)

    def rmse(e, mask):
        return float(np.sqrt(np.mean(e[mask] ** 2)))

    # -- RMSE table -----------------------------------------------------------
    t0, t1 = OUTAGE_START * dt, OUTAGE_END * dt
    print('=== GPS-outage experiment ===')
    print(f'  Outage: frame {OUTAGE_START}..{OUTAGE_END} '
          f'({t0:.1f}s .. {t1:.1f}s, duration {t1 - t0:.1f}s)\n')
    print(f'  {"RMSE [m]":<16}{"normal":>10}{"outage":>10}{"overall":>10}')
    print('  ' + '-' * 46)
    for name, e in (('GPS-only', gps_err), ('Dead-reckoning', dr_err),
                    ('ESKF fusion', kf_err)):
        print(f'  {name:<16}{rmse(e, normal_mask):>10.3f}'
              f'{rmse(e, outage_mask):>10.3f}{rmse(e, np.ones(n, bool)):>10.3f}')
    print()
    print(f'  During outage, ESKF is '
          f'{rmse(gps_err, outage_mask) / rmse(kf_err, outage_mask):.1f}x '
          f'better than frozen GPS-only.')
    print(f'  Max error during outage:  GPS-only={gps_err[outage_mask].max():.2f} m, '
          f'ESKF={kf_err[outage_mask].max():.2f} m')
    print(f'  ESKF error at outage end (frame {OUTAGE_END - 1}): '
          f'{kf_err[OUTAGE_END - 1]:.2f} m  ->  '
          f'after recovery (frame {OUTAGE_END + 20}): {kf_err[OUTAGE_END + 20]:.2f} m')

    # -- Figure ---------------------------------------------------------------
    fig, (ax_t, ax_e) = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle(
        f'Phase 3b GPS-outage -- {n} frames x {dt}s, GPS sigma={GPS_SIGMA} m, '
        f'outage {t0:.1f}-{t1:.1f}s', fontsize=13)

    # Trajectory
    ax_t.plot(gt[:, 0],  gt[:, 1],  color='green',      lw=1.8, label='Ground truth')
    ax_t.plot(gps[:, 0], gps[:, 1], color='royalblue',  lw=0.7, alpha=0.55,
              label=f'GPS-only (outage={rmse(gps_err, outage_mask):.2f} m)')
    ax_t.plot(dr[:, 0],  dr[:, 1],  color='crimson',    lw=1.2, alpha=0.8,
              label=f'Dead-reckoning ({rmse(dr_err, np.ones(n, bool)):.2f} m)')
    ax_t.plot(kf[:, 0],  kf[:, 1],  color='darkorange', lw=1.6,
              label=f'ESKF (outage={rmse(kf_err, outage_mask):.2f} m)')

    # Highlight the ESKF segment flown blind (IMU-only) during the outage
    seg = slice(OUTAGE_START, OUTAGE_END)
    ax_t.plot(kf[seg, 0], kf[seg, 1], color='red', lw=2.6, alpha=0.9,
              label='ESKF during outage (IMU only)')

    # Frozen GPS marker + outage start/end markers on the ESKF track
    ax_t.plot(gps[OUTAGE_START, 0], gps[OUTAGE_START, 1], 'X', color='royalblue',
              ms=11, mec='k', mew=0.6, label='GPS frozen here')
    ax_t.plot(kf[OUTAGE_START, 0], kf[OUTAGE_START, 1], 'o', color='red', ms=8, mec='k')
    ax_t.plot(kf[OUTAGE_END - 1, 0], kf[OUTAGE_END - 1, 1], 's', color='red', ms=8, mec='k')
    ax_t.annotate('GPS lost', (kf[OUTAGE_START, 0], kf[OUTAGE_START, 1]),
                  fontsize=9, color='red', xytext=(6, 8), textcoords='offset points')
    ax_t.annotate('GPS back', (kf[OUTAGE_END - 1, 0], kf[OUTAGE_END - 1, 1]),
                  fontsize=9, color='red', xytext=(6, -12), textcoords='offset points')

    # 95% ellipses: watch them inflate during the outage, shrink after recovery
    for fr in ELLIPSE_FRAMES:
        if 0 <= fr < n:
            draw_ellipse(ax_t, kf[fr], cov_to_ue4(kf_covs[fr]), 'darkorange')
            ax_t.annotate(f'{fr}', kf[fr], fontsize=8, color='darkorange',
                          xytext=(4, 4), textcoords='offset points')

    ax_t.plot(gt[0, 0], gt[0, 1], 'o', color='green', ms=8)
    ax_t.plot(gt[-1, 0], gt[-1, 1], 's', color='green', ms=8)
    ax_t.set_xlabel('X [m, UE4]')
    ax_t.set_ylabel('Y [m, UE4]')
    ax_t.set_title('Trajectory (red = ESKF coasting on IMU during GPS outage)')
    ax_t.legend(fontsize=8, loc='best')
    ax_t.set_aspect('equal')
    ax_t.grid(True, alpha=0.3)

    # Per-frame error with outage window shaded
    frames = np.arange(n)
    ax_e.axvspan(OUTAGE_START, OUTAGE_END, color='gray', alpha=0.2)
    ax_e.plot(frames, gps_err, color='royalblue', lw=0.8, alpha=0.7, label='GPS-only error')
    ax_e.plot(frames, dr_err,  color='crimson',   lw=1.0, label='DR error')
    ax_e.plot(frames, kf_err,  color='darkorange', lw=1.3, label='ESKF error')
    ax_e.set_xlabel('Frame')
    ax_e.set_ylabel('Position error [m]')
    ax_e.set_title('Per-frame 2-D error (grey = GPS outage)')
    handles, labels = ax_e.get_legend_handles_labels()
    handles.append(Patch(facecolor='gray', alpha=0.2, label='GPS outage'))
    ax_e.legend(handles=handles, fontsize=9)
    ax_e.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\nPlot saved -> {OUT_PNG}')


if __name__ == '__main__':
    main()
