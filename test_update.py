#!/usr/bin/env python
"""
Step 2 test: full ESKF loop (predict + GPS update every frame).
Gates:
  - ESKF RMSE < GPS-only RMSE  (filter must beat raw measurements)
  - ESKF RMSE < predict-only RMSE (~5.3 m from step 1)
  - position std (sqrt of P diag) converges to a steady value well
    below GPS sigma (3 m)
"""

import numpy as np
from eskf import ESKF, load_carla_data, quat_from_yaw

data = load_carla_data('sensor_data.csv', 'metadata.json')
dt, n = data['dt'], data['n']
meta = data['meta']
gt = data['gt_p']

f = ESKF(
    p0=np.array([data['gps'][0, 0], data['gps'][0, 1], gt[0, 2]]),  # init from GPS, not GT
    v0=np.zeros(3),
    q0=quat_from_yaw(data['gt_yaw'][0]),
    dt=dt,
    sigma_accel=meta['noise']['imu_accel_stddev_mps2'],
    sigma_gyro=meta['noise']['imu_gyro_stddev_rads'],
    gps_sigma=3.0,
)

traj = np.empty((n, 3))
pstd = np.empty((n, 2))          # sqrt of P[0,0], P[1,1]
traj[0] = f.p
pstd[0] = np.sqrt(np.diag(f.P)[:2])

for k in range(1, n):
    f.predict(data['accel'][k-1], data['gyro'][k-1])
    f.update_gps(data['gps'][k])
    traj[k] = f.p
    pstd[k] = np.sqrt(np.diag(f.P)[:2])

eskf_err = np.hypot(traj[:, 0] - gt[:, 0], traj[:, 1] - gt[:, 1])
gps_err = np.hypot(data['gps'][:, 0] - gt[:, 0], data['gps'][:, 1] - gt[:, 1])

eskf_rmse = float(np.sqrt(np.mean(eskf_err**2)))
gps_rmse = float(np.sqrt(np.mean(gps_err**2)))

print('Full ESKF loop:')
print(f'  ESKF RMSE : {eskf_rmse:.3f} m')
print(f'  GPS  RMSE : {gps_rmse:.3f} m   (raw measurements)')
print(f'  DR   RMSE : 5.25 m  (predict-only, step 1)')
print(f'  ESKF max error: {eskf_err.max():.2f} m (frame {eskf_err.argmax()})')
print()
print(f'  P pos-std frame   0: ({pstd[0,0]:.2f}, {pstd[0,1]:.2f}) m')
print(f'  P pos-std frame  20: ({pstd[20,0]:.2f}, {pstd[20,1]:.2f}) m')
print(f'  P pos-std frame 499: ({pstd[499,0]:.2f}, {pstd[499,1]:.2f}) m')
print()
print(f'  bias_a estimate: {f.b_a.round(4)}  (expect ~0, CARLA has no real bias)')
print(f'  bias_g estimate: {f.b_g.round(5)}  (expect ~0)')

ok = eskf_rmse < gps_rmse and eskf_rmse < 5.25 and pstd[499, 0] < 3.0
print(f'\nSanity: {"PASS" if ok else "FAIL"}')
