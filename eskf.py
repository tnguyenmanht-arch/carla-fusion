#!/usr/bin/env python
"""
Error-State Kalman Filter (15-state) for GPS+IMU fusion.
State: [p(3), v(3), delta_theta(3), b_a(3), b_g(3)]

All math is RIGHT-HANDED (Hamilton quaternions, CCW-positive yaw),
following Sola 2017 "Quaternion kinematics for the error-state Kalman filter".
CARLA's left-handed data must be converted before feeding this filter
(see load_carla_data below).
"""

import csv
import json
import math
import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])   # world frame, Z up
DEG = math.pi / 180.0

# metres per degree (same as phase2_baseline.py)
R_LAT = 110540.0
R_LON = 111320.0


# ---------------------------------------------------------------------------
# Quaternion utilities (Hamilton convention: q = [w, x, y, z], right-handed)
# ---------------------------------------------------------------------------

def quat_mult(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def quat_from_rotvec(rv):
    """Exp map: rotation vector (axis*angle, rad) -> quaternion."""
    angle = np.linalg.norm(rv)
    if angle < 1e-12:
        return np.array([1.0, 0.5*rv[0], 0.5*rv[1], 0.5*rv[2]])  # small-angle
    axis = rv / angle
    s = math.sin(angle / 2.0)
    return np.array([math.cos(angle / 2.0), axis[0]*s, axis[1]*s, axis[2]*s])


def quat_to_rot(q):
    """Quaternion -> 3x3 rotation matrix (body -> world)."""
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-w*z),   2*(x*z+w*y)],
        [  2*(x*y+w*z), 1-2*(x*x+z*z),   2*(y*z-w*x)],
        [  2*(x*z-w*y),   2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])


def quat_from_yaw(yaw):
    """Quaternion for pure yaw rotation (rad, CCW about +Z)."""
    return np.array([math.cos(yaw/2), 0.0, 0.0, math.sin(yaw/2)])


def quat_normalize(q):
    return q / np.linalg.norm(q)


def skew(v):
    return np.array([
        [    0, -v[2],  v[1]],
        [ v[2],     0, -v[0]],
        [-v[1],  v[0],     0],
    ])


# ---------------------------------------------------------------------------
# CARLA data loading + left-hand -> right-hand conversion
# ---------------------------------------------------------------------------
# UE4 is left-handed; this filter is right-handed. Mirror through Y:
#   polar vectors  (pos, vel, accel):  (x, y, z) -> (x, -y, z)
#   pseudo-vectors (angular velocity): (x, y, z) -> (-x, y, -z)
#   yaw: CW-positive -> CCW-positive:  yaw -> -yaw
# Plotting back in UE4 coords just means negating y again.

def load_carla_data(csv_path, meta_path):
    with open(meta_path) as f:
        meta = json.load(f)
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) for r in rows])

    ref_lat = meta['geo_reference']['lat']
    ref_lon = meta['geo_reference']['lon']
    lat, lon = col('gps_lat'), col('gps_lon')
    # Same projection as phase2 (gps_y = +dlat*R_LAT verified there),
    # then mirrored to right-handed (y -> -y).
    gps_x = (lon - ref_lon) * math.cos(math.radians(ref_lat)) * R_LON
    gps_y_ue4 = (lat - ref_lat) * R_LAT

    data = {
        'dt': meta['fixed_delta_seconds'],
        'n': len(rows),
        # right-handed quantities
        'gps': np.column_stack([gps_x, -gps_y_ue4]),
        'gt_p': np.column_stack([col('gt_x'), -col('gt_y'), col('gt_z')]),
        'gt_yaw': -col('gt_yaw') * DEG,                       # rad, CCW
        'accel': np.column_stack([col('accel_x'), -col('accel_y'), col('accel_z')]),
        'gyro': np.column_stack([-col('gyro_x'), col('gyro_y'), -col('gyro_z')]),
        'meta': meta,
    }
    return data


# ---------------------------------------------------------------------------
# ESKF
# ---------------------------------------------------------------------------

class ESKF:
    """
    Nominal state: p(3), v(3), q(4); biases b_a(3), b_g(3).
    Error state (15): [dp, dv, dtheta, db_a, db_g]; always zero outside
    update -- only its covariance P is tracked.
    """

    def __init__(self, p0, v0, q0, dt,
                 sigma_accel, sigma_gyro,
                 sigma_accel_bias=1e-4, sigma_gyro_bias=1e-5,
                 gps_sigma=3.0):
        self.p = np.asarray(p0, dtype=float)
        self.v = np.asarray(v0, dtype=float)
        self.q = quat_normalize(np.asarray(q0, dtype=float))
        self.b_a = np.zeros(3)
        self.b_g = np.zeros(3)
        self.dt = dt

        # Initial covariance: confident in p (seeded from GT/GPS),
        # uncertain in v, somewhat uncertain in heading, biases near zero.
        self.P = np.diag([
            1.0, 1.0, 1.0,          # p   (m^2)
            4.0, 4.0, 4.0,          # v   ((m/s)^2)
            0.02, 0.02, 0.02,       # theta (rad^2)
            1e-4, 1e-4, 1e-4,       # b_a
            1e-6, 1e-6, 1e-6,       # b_g
        ])

        # Process noise per step (Sola eq. 262: variances scale with dt^2)
        qv = (sigma_accel * dt) ** 2
        qt = (sigma_gyro * dt) ** 2
        qba = (sigma_accel_bias * dt) ** 2
        qbg = (sigma_gyro_bias * dt) ** 2
        self.Q = np.diag([0]*3 + [qv]*3 + [qt]*3 + [qba]*3 + [qbg]*3)

        # GPS measures (x, y) only
        self.H = np.zeros((2, 15))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.R = np.eye(2) * gps_sigma ** 2

    # -- Predict -------------------------------------------------------------

    def predict(self, accel_meas, gyro_meas):
        dt = self.dt
        a = accel_meas - self.b_a           # bias-corrected specific force (body)
        w = gyro_meas - self.b_g            # bias-corrected angular rate (body)

        R = quat_to_rot(self.q)
        a_world = R @ a + GRAVITY           # remove gravity (accel is specific force)

        # Nominal state integration (Euler; position uses 2nd-order term)
        self.p = self.p + self.v * dt + 0.5 * a_world * dt * dt
        self.v = self.v + a_world * dt
        self.q = quat_normalize(quat_mult(self.q, quat_from_rotvec(w * dt)))

        # Error covariance propagation: P = F P F^T + Q
        F = np.eye(15)
        F[0:3, 3:6] = np.eye(3) * dt                  # dp <- dv
        F[3:6, 6:9] = -R @ skew(a) * dt               # dv <- dtheta
        F[3:6, 9:12] = -R * dt                        # dv <- db_a
        F[6:9, 6:9] = np.eye(3) - skew(w * dt)        # dtheta rotates with w
        F[6:9, 12:15] = -np.eye(3) * dt               # dtheta <- db_g
        self.P = F @ self.P @ F.T + self.Q

    # -- Update (GPS position, 2D) --------------------------------------------

    def update_gps(self, z_xy):
        y = np.asarray(z_xy) - self.p[:2]             # innovation
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        dx = K @ y                                    # error-state estimate

        # Inject into nominal
        self.p += dx[0:3]
        self.v += dx[3:6]
        self.q = quat_normalize(quat_mult(self.q, quat_from_rotvec(dx[6:9])))
        self.b_a += dx[9:12]
        self.b_g += dx[12:15]

        # Covariance update (Joseph-lite) + error reset (dx -> 0 implicit)
        I_KH = np.eye(15) - K @ self.H
        self.P = I_KH @ self.P
