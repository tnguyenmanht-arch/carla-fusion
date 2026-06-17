#!/usr/bin/env python
"""
Phase 1: Data collection for sensor fusion localization.
Sensors: GNSS + IMU + LiDAR (ray_cast) on Town03, synchronous mode 20 Hz.
Output:
  sensor_data.csv  -- per-frame metadata + ground truth
  lidar/<frame>.npy -- LiDAR point clouds (XYZI, float32, shape Nx4)
  metadata.json    -- geo-reference, noise params, coordinate conventions
"""

import carla
import csv
import json
import math
import numpy as np
import os
import queue
import random
import sys

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
HOST = 'localhost'
PORT = 2000
TIMEOUT = 10.0
VEHICLE_BP = 'vehicle.lincoln.mkz_2020'
FIXED_DELTA = 0.05          # 20 Hz
NUM_FRAMES = 500
WARMUP_FRAMES = 10          # discard first N ticks so sensors settle
OUTPUT_CSV = 'sensor_data.csv'
LIDAR_DIR = 'lidar'

# Noise parameters — consumer-grade sensor model
# GNSS: ~3 m horizontal (3/111320 deg), 0.5 m vertical
GNSS_LAT_STDDEV = 2.7e-5   # degrees  (~3 m)
GNSS_LON_STDDEV = 2.7e-5   # degrees  (~3 m)
GNSS_ALT_STDDEV = 0.5      # metres
# IMU: typical MEMS values
IMU_ACCEL_STDDEV = 0.015   # m/s²
IMU_GYRO_STDDEV  = 0.001   # rad/s

OUTPUT_META = 'metadata.json'

CSV_FIELDS = [
    'frame', 'timestamp',
    'gps_lat', 'gps_lon', 'gps_alt',
    'accel_x', 'accel_y', 'accel_z',   # m/s²
    'gyro_x', 'gyro_y', 'gyro_z',       # rad/s (raw sensor output, NOT converted to degrees)
    'gt_x', 'gt_y', 'gt_z',             # UE4 world coords (metres); Y axis points RIGHT (left-hand system)
    'gt_roll', 'gt_pitch',               # degrees
    # gt_yaw: degrees, CLOCKWISE positive looking down (UE4 left-hand convention).
    # 0° = +X (East in UE4 default). Negate to get standard CCW yaw for EKF/ROS.
    'gt_yaw',
    'lidar_points',                      # number of points in this scan
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def retrieve_for_frame(q: queue.Queue, frame: int, timeout: float = 2.0):
    """
    Pop items from q until we get one whose .frame matches `frame`.
    Mirrors CarlaSyncMode._retrieve_data from synchronous_mode.py.
    """
    while True:
        data = q.get(timeout=timeout)
        if data.frame == frame:
            return data


def spawn_sensors(world, vehicle, bp_lib):
    sensors = {}

    # -- GNSS ----------------------------------------------------------------
    gnss_bp = bp_lib.find('sensor.other.gnss')
    gnss_bp.set_attribute('sensor_tick', '0.0')      # fire every tick; '0.0' avoids float drift
    gnss_bp.set_attribute('noise_lat_stddev',  str(GNSS_LAT_STDDEV))
    gnss_bp.set_attribute('noise_lon_stddev',  str(GNSS_LON_STDDEV))
    gnss_bp.set_attribute('noise_alt_stddev',  str(GNSS_ALT_STDDEV))
    sensors['gnss'] = world.spawn_actor(
        gnss_bp,
        carla.Transform(carla.Location(x=1.0, z=2.8)),
        attach_to=vehicle,
    )

    # -- IMU -----------------------------------------------------------------
    imu_bp = bp_lib.find('sensor.other.imu')
    imu_bp.set_attribute('sensor_tick', '0.0')
    imu_bp.set_attribute('noise_accel_stddev_x', str(IMU_ACCEL_STDDEV))
    imu_bp.set_attribute('noise_accel_stddev_y', str(IMU_ACCEL_STDDEV))
    imu_bp.set_attribute('noise_accel_stddev_z', str(IMU_ACCEL_STDDEV))
    imu_bp.set_attribute('noise_gyro_stddev_x',  str(IMU_GYRO_STDDEV))
    imu_bp.set_attribute('noise_gyro_stddev_y',  str(IMU_GYRO_STDDEV))
    imu_bp.set_attribute('noise_gyro_stddev_z',  str(IMU_GYRO_STDDEV))
    sensors['imu'] = world.spawn_actor(
        imu_bp,
        carla.Transform(),
        attach_to=vehicle,
    )

    # -- LiDAR ---------------------------------------------------------------
    lidar_bp = bp_lib.find('sensor.lidar.ray_cast')
    lidar_bp.set_attribute('channels', '32')
    lidar_bp.set_attribute('range', '50.0')
    lidar_bp.set_attribute('points_per_second', '112000')  # 32ch * 20Hz * ~175pts/ch
    lidar_bp.set_attribute('rotation_frequency', str(1.0 / FIXED_DELTA))  # 20 Hz
    lidar_bp.set_attribute('upper_fov', '15.0')
    lidar_bp.set_attribute('lower_fov', '-25.0')
    lidar_bp.set_attribute('sensor_tick', '0.0')
    sensors['lidar'] = world.spawn_actor(
        lidar_bp,
        carla.Transform(carla.Location(x=0.0, z=2.4)),
        attach_to=vehicle,
    )

    return sensors


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def drain_queues(sensor_queues):
    """Discard all data currently sitting in sensor queues."""
    for q in sensor_queues.values():
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(LIDAR_DIR, exist_ok=True)

    client = carla.Client(HOST, PORT)
    client.set_timeout(60.0)

    world = client.get_world()
    original_settings = world.get_settings()

    actor_list = []
    sensor_queues = {}
    tm = None

    try:
        # -- Synchronous mode ------------------------------------------------
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA
        world.apply_settings(settings)

        # TrafficManager must also be synchronous
        tm = client.get_trafficmanager(8000)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(0)

        # -- Spawn vehicle ---------------------------------------------------
        bp_lib = world.get_blueprint_library()
        vehicle_bp = bp_lib.find(VEHICLE_BP)
        if vehicle_bp is None:
            raise RuntimeError(f'Blueprint not found: {VEHICLE_BP}')

        spawn_points = world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError('No spawn points found in map')

        vehicle = world.spawn_actor(vehicle_bp, random.choice(spawn_points))
        actor_list.append(vehicle)
        vehicle.set_autopilot(True, 8000)
        # Ignore traffic lights and signs so vehicle doesn't stall at red lights.
        # vehicle_percentage_speed_difference(-30) = 30% above speed limit.
        tm.ignore_lights_percentage(vehicle, 100)
        tm.ignore_signs_percentage(vehicle, 100)
        tm.vehicle_percentage_speed_difference(vehicle, -30)
        print(f'Spawned {VEHICLE_BP} (id={vehicle.id})')

        # -- Save metadata (geo-reference, noise, conventions) ---------------
        # geo_ref is the lat/lon/alt that corresponds to UE4 world origin (0,0,0).
        # Required later to convert gps_lat/lon → metres in the same frame as gt_x/gt_y.
        actual_map = world.get_map().name
        print(f'Using map: {actual_map}')
        geo_ref = world.get_map().transform_to_geolocation(carla.Location(0, 0, 0))
        metadata = {
            'map': actual_map,
            'vehicle': VEHICLE_BP,
            'fixed_delta_seconds': FIXED_DELTA,
            'num_frames': NUM_FRAMES,
            'warmup_frames': WARMUP_FRAMES,
            'geo_reference': {
                'lat': geo_ref.latitude,
                'lon': geo_ref.longitude,
                'alt': geo_ref.altitude,
            },
            'noise': {
                'gnss_lat_stddev_deg': GNSS_LAT_STDDEV,
                'gnss_lon_stddev_deg': GNSS_LON_STDDEV,
                'gnss_alt_stddev_m':   GNSS_ALT_STDDEV,
                'imu_accel_stddev_mps2': IMU_ACCEL_STDDEV,
                'imu_gyro_stddev_rads':  IMU_GYRO_STDDEV,
            },
            'conventions': {
                'coordinate_system': 'UE4 left-hand: X=forward, Y=right, Z=up',
                'gt_yaw': 'degrees, clockwise-positive looking down; negate for standard CCW/ROS',
                'gyro_unit': 'rad/s raw',
                'accel_unit': 'm/s^2',
                'timestamp': 'simulation seconds from episode start',
            },
        }
        with open(OUTPUT_META, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f'Metadata saved: {OUTPUT_META}')

        # -- Spawn sensors and wire queues ------------------------------------
        sensors = spawn_sensors(world, vehicle, bp_lib)
        for name, sensor in sensors.items():
            actor_list.append(sensor)
            q = queue.Queue()
            sensor.listen(q.put)
            sensor_queues[name] = q
            print(f'  Sensor: {name} ({sensor.type_id})')

        # -- Warm-up ---------------------------------------------------------
        print(f'Warming up ({WARMUP_FRAMES} ticks)...')
        for _ in range(WARMUP_FRAMES):
            world.tick()
            drain_queues(sensor_queues)

        # -- Movement check: abort if vehicle is stuck -----------------------
        # Common cause: spawn point at intersection with no clear path for TM.
        # Fix: manual throttle for 40 frames to break free, then re-enable autopilot.
        print('Checking vehicle movement (30 frames)...')
        moving = False
        for _ in range(30):
            world.tick()
            drain_queues(sensor_queues)
            vel = vehicle.get_velocity()
            speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)  # m/s
            if speed > 1.0:
                moving = True
                break

        if not moving:
            print('  Vehicle stuck — applying manual throttle to unstick...')
            vehicle.set_autopilot(False, 8000)
            kick = carla.VehicleControl(throttle=0.8, steer=0.0, brake=0.0)
            for _ in range(40):
                vehicle.apply_control(kick)
                world.tick()
                drain_queues(sensor_queues)
            vehicle.set_autopilot(True, 8000)
            tm.ignore_lights_percentage(vehicle, 100)
            tm.ignore_signs_percentage(vehicle, 100)
            tm.vehicle_percentage_speed_difference(vehicle, -30)
            for _ in range(20):
                world.tick()
                drain_queues(sensor_queues)
            vel = vehicle.get_velocity()
            speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
            print(f'  Speed after unstick: {speed:.2f} m/s')
        else:
            vel = vehicle.get_velocity()
            speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
            print(f'  Vehicle moving: {speed:.2f} m/s')

        # -- Collect data ----------------------------------------------------
        print(f'Collecting {NUM_FRAMES} frames (fixed_delta={FIXED_DELTA}s)...')

        with open(OUTPUT_CSV, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=CSV_FIELDS)
            writer.writeheader()

            for frame_idx in range(NUM_FRAMES):
                world_frame = world.tick()

                gnss_data = retrieve_for_frame(sensor_queues['gnss'], world_frame)
                imu_data = retrieve_for_frame(sensor_queues['imu'], world_frame)
                lidar_data = retrieve_for_frame(sensor_queues['lidar'], world_frame)

                # Ground truth from physics state (not transform cache)
                transform = vehicle.get_transform()
                loc = transform.location
                rot = transform.rotation

                # Save LiDAR point cloud: each point is [x, y, z, intensity]
                pts = np.frombuffer(lidar_data.raw_data, dtype=np.float32).reshape(-1, 4)
                np.save(os.path.join(LIDAR_DIR, f'{frame_idx:05d}.npy'), pts)

                writer.writerow({
                    'frame': frame_idx,
                    'timestamp': gnss_data.timestamp,
                    'gps_lat': gnss_data.latitude,
                    'gps_lon': gnss_data.longitude,
                    'gps_alt': gnss_data.altitude,
                    'accel_x': imu_data.accelerometer.x,
                    'accel_y': imu_data.accelerometer.y,
                    'accel_z': imu_data.accelerometer.z,
                    'gyro_x': imu_data.gyroscope.x,
                    'gyro_y': imu_data.gyroscope.y,
                    'gyro_z': imu_data.gyroscope.z,
                    'gt_x': loc.x,
                    'gt_y': loc.y,
                    'gt_z': loc.z,
                    'gt_roll': rot.roll,
                    'gt_pitch': rot.pitch,
                    'gt_yaw': rot.yaw,
                    'lidar_points': len(pts),
                })

                if frame_idx % 50 == 0:
                    print(f'  [{frame_idx:3d}/{NUM_FRAMES}] '
                          f'lat={gnss_data.latitude:.6f} '
                          f'lon={gnss_data.longitude:.6f} '
                          f'pts={len(pts)}')

        print(f'\nDone.')
        print(f'  CSV   : {os.path.abspath(OUTPUT_CSV)}')
        print(f'  LiDAR : {os.path.abspath(LIDAR_DIR)}/ ({NUM_FRAMES} x .npy)')

    finally:
        print('Cleaning up...')
        # Restore async mode first so the server stops waiting for ticks.
        # Must tick once to flush the settings change before destroying actors.
        try:
            world.apply_settings(original_settings)
            world.tick()
        except Exception:
            pass
        if tm is not None:
            try:
                tm.set_synchronous_mode(False)
            except Exception:
                pass
        for actor in reversed(actor_list):
            try:
                actor.destroy()
            except Exception:
                pass


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nCancelled by user.')
        sys.exit(0)
