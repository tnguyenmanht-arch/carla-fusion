#!/usr/bin/env python
"""
Step 1 test: ESKF nominal predict ONLY (no GPS update).
This is 3-D dead-reckoning -- expect it to track well early and drift
over 25 s. Sanity gates:
  - error at frame 100 (5 s) should be < ~10 m
  - error grows superlinearly (DR signature), final error >> early error
  - z stays bounded (gravity handled correctly; if it blows up to
    thousands of metres the sign of GRAVITY or accel is wrong)
"""

import numpy as np
from eskf import ESKF, load_carla_data, quat_from_yaw

data = load_carla_data('sensor_data.csv', 'metadata.json')
dt, n = data['dt'], data['n']
meta = data['meta']

f = ESKF(
    p0=data['gt_p'][0],
    v0=np.zeros(3),
    q0=quat_from_yaw(data['gt_yaw'][0]),
    dt=dt,
    sigma_accel=meta['noise']['imu_accel_stddev_mps2'],
    sigma_gyro=meta['noise']['imu_gyro_stddev_rads'],
)

traj = np.empty((n, 3))
traj[0] = f.p
for k in range(1, n):
    f.predict(data['accel'][k-1], data['gyro'][k-1])
    traj[k] = f.p

err2d = np.hypot(traj[:, 0] - data['gt_p'][:, 0], traj[:, 1] - data['gt_p'][:, 1])
errz = np.abs(traj[:, 2] - data['gt_p'][:, 2])

print('Predict-only (3-D dead reckoning):')
for fr in (50, 100, 200, 300, 499):
    print(f'  frame {fr:3d} ({fr*dt:5.1f}s):  2D err = {err2d[fr]:8.2f} m   z err = {errz[fr]:7.2f} m')
print(f'  RMSE 2D: {np.sqrt(np.mean(err2d**2)):.2f} m')

ok = err2d[100] < 10.0 and errz.max() < 50.0 and err2d[499] > err2d[100]
print(f'\nSanity: {"PASS" if ok else "FAIL"} '
      f'(err@5s={err2d[100]:.1f}m, max z err={errz.max():.1f}m, '
      f'growing={err2d[499] > err2d[100]})')
