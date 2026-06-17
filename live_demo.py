#!/usr/bin/env python
"""
Live demo: real-time ESKF fusion visualized inside CARLA + a pygame window.
Per tick:
  - read GNSS + IMU (sync mode, 20 Hz)
  - ESKF predict every tick; GPS update at 5 Hz (every 4th tick)
  - draw debug trails in CARLA: red=GPS fix, green=ground truth, blue=ESKF
    (life_time=2 s -> three colored trails behind the vehicle)
  - draw a separate 400x400 pygame window: bird's-eye ADAS view (north-up,
    1 px = 0.5 m, 200x200 m). Vehicle is a rotating arrow at the centre; the
    map scrolls with it. Three trails (red=GPS, green=GT, blue=ESKF) + a HUD
    (speed, GPS/ESKF RMSE, frame, GPS link status ACTIVE/OUTAGE).
  - optional simulated GPS outage window (ENABLE_OUTAGE) during which the
    filter coasts on IMU and the HUD shows OUTAGE
  - spectator auto-follows top-down in the CARLA window
Also writes demo_data.csv for offline analysis.

If pygame is missing or a window can't be created, the demo falls back to
CARLA-only visualization (the pygame part is skipped, everything else runs).

Run with a normal CARLA window (no -RenderOffscreen). A low resolution keeps
GPU load light, e.g.:  CarlaUE4.exe -ResX=800 -ResY=600 -quality-level=Low
"""

import carla
import csv
import math
import queue
import random
import sys
import time
from collections import deque
import numpy as np

from eskf import ESKF, quat_from_yaw, R_LAT, R_LON, DEG

# Optional pygame -- demo still runs (CARLA-only) if it's not available.
try:
    import pygame
    HAVE_PYGAME = True
except ImportError:
    HAVE_PYGAME = False

# ---------------------------------------------------------------------------
# Config (mirrors collect_data.py)
# ---------------------------------------------------------------------------
HOST, PORT = 'localhost', 2000
VEHICLE_BP = 'vehicle.lincoln.mkz_2020'
FIXED_DELTA = 0.05            # 20 Hz
NUM_FRAMES = 1000             # 1000 * 0.05 s = 50 s of simulated time
WARMUP_FRAMES = 10
GPS_UPDATE_EVERY = 4          # ticks -> 5 Hz GPS update for the filter
REALTIME = True              # pace the loop to ~1x so 1000 frames ~= 50 s wall-clock
OUTPUT_CSV = 'demo_data.csv'

# Optional simulated GPS outage (set ENABLE_OUTAGE=False to disable).
ENABLE_OUTAGE = True
OUTAGE_START, OUTAGE_END = 450, 600   # frames; HUD shows OUTAGE, ESKF coasts

TRAIL_LIFE = 2.0             # seconds each debug point stays visible
POINT_SIZE = 0.1
DRAW_Z_OFFSET = 0.5           # draw above ground so points aren't buried
SPECTATOR_HEIGHT = 20.0       # top-down camera height (m); lower = lighter GPU load

HUD_UPDATE_EVERY = 10         # refresh HUD RMSE text every N frames

GNSS_LAT_STDDEV = 2.7e-5
GNSS_LON_STDDEV = 2.7e-5
GNSS_ALT_STDDEV = 0.5
IMU_ACCEL_STDDEV = 0.015
IMU_GYRO_STDDEV = 0.001

COLOR_GPS = carla.Color(255, 0, 0)      # red
COLOR_GT = carla.Color(0, 255, 0)       # green
COLOR_ESKF = carla.Color(0, 100, 255)   # blue

CSV_FIELDS = [
    'frame', 'timestamp',
    'gps_lat', 'gps_lon', 'gps_alt',
    'accel_x', 'accel_y', 'accel_z',
    'gyro_x', 'gyro_y', 'gyro_z',
    'gt_x', 'gt_y', 'gt_z', 'gt_roll', 'gt_pitch', 'gt_yaw',
    'eskf_x', 'eskf_y',          # ESKF estimate in UE4 coords
    'gps_updated',                # 1 if the filter ingested GPS this tick
]


# ---------------------------------------------------------------------------
# pygame trajectory window (auto-fit to all points seen so far)
# ---------------------------------------------------------------------------

class TrajViz:
    """Bird's-eye ADAS view (north-up): the camera scrolls with the vehicle,
    which sits at the centre as a rotating arrow icon. Three trails fall behind
    it -- red=GPS (raw), green=ground truth, blue=ESKF. HUD shows speed, RMSE,
    frame and GPS link status. Scale: 1 px = 0.5 m (200 m x 200 m view)."""

    SIZE = 400
    PX_PER_M = 2.0          # 1 px = 0.5 m  ->  400 px = 200 m
    GRID_M = 25             # grid spacing in metres
    GPS_TRAIL = 50
    GT_TRAIL = 150
    ESKF_TRAIL = 150

    BG = (15, 15, 20)
    GRID = (38, 38, 48)
    C_GPS = (255, 70, 70)
    C_GT = (70, 220, 80)
    C_ESKF = (80, 140, 255)
    C_TEXT = (230, 230, 230)
    C_HUD = (235, 235, 130)
    C_ACTIVE = (70, 220, 80)
    C_OUTAGE = (255, 70, 70)
    C_ICON = (255, 220, 60)

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((self.SIZE, self.SIZE))
        pygame.display.set_caption("ESKF bird's-eye (north-up, 1px=0.5m)")
        self.font = pygame.font.SysFont('consolas', 14)
        self.font_sm = pygame.font.SysFont('consolas', 12)
        self.gps = deque(maxlen=self.GPS_TRAIL)
        self.gt = deque(maxlen=self.GT_TRAIL)
        self.eskf = deque(maxlen=self.ESKF_TRAIL)
        self.rmse = (0.0, 0.0)

    def add_gt(self, p):    self.gt.append(p)
    def add_eskf(self, p):  self.eskf.append(p)
    def add_gps(self, p):   self.gps.append(p)   # skipped during outage (no fix)

    def set_rmse(self, gps_rmse, eskf_rmse):
        self.rmse = (gps_rmse, eskf_rmse)

    def pump(self):
        """Process OS events so the window doesn't go 'not responding'.
        Returns False if the user asked to close the window."""
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False
        return True

    def _w2s(self, p, cx, cy):
        """World UE4 (x, y) -> screen px, centred on the vehicle, north-up."""
        return (int(self.SIZE / 2 + (p[0] - cx) * self.PX_PER_M),
                int(self.SIZE / 2 - (p[1] - cy) * self.PX_PER_M))

    def _draw_grid(self, cx, cy):
        half_m = self.SIZE / 2 / self.PX_PER_M
        x = math.floor((cx - half_m) / self.GRID_M) * self.GRID_M
        while x <= cx + half_m:
            sx = self._w2s((x, cy), cx, cy)[0]
            pygame.draw.line(self.screen, self.GRID, (sx, 0), (sx, self.SIZE), 1)
            x += self.GRID_M
        y = math.floor((cy - half_m) / self.GRID_M) * self.GRID_M
        while y <= cy + half_m:
            sy = self._w2s((cx, y), cx, cy)[1]
            pygame.draw.line(self.screen, self.GRID, (0, sy), (self.SIZE, sy), 1)
            y += self.GRID_M

    def _draw_vehicle(self, yaw_deg):
        # UE4 yaw is CW-positive, 0 deg = +X. Screen maps (dx, dy) -> (dx, -dy).
        yaw = math.radians(yaw_deg)
        fx, fy = math.cos(yaw), -math.sin(yaw)   # unit "forward" on screen
        px, py = -fy, fx                         # unit "left" (perp to forward)
        c = self.SIZE / 2
        # chevron arrow in (forward, lateral) px -- not to scale, for visibility
        body = [(16, 0), (-9, 8), (-4, 0), (-9, -8)]
        pts = [(c + f * fx + l * px, c + f * fy + l * py) for f, l in body]
        pygame.draw.polygon(self.screen, self.C_ICON, pts)
        pygame.draw.polygon(self.screen, (40, 40, 40), pts, 1)

    def render(self, center, yaw_deg, speed, frame, total, status):
        cx, cy = center
        self.screen.fill(self.BG)
        self._draw_grid(cx, cy)

        # GPS first (noisiest), then GT, then ESKF on top
        for pts, col, w in ((self.gps, self.C_GPS, 1),
                            (self.gt, self.C_GT, 2),
                            (self.eskf, self.C_ESKF, 2)):
            if len(pts) >= 2:
                pygame.draw.lines(self.screen, col, False,
                                  [self._w2s(p, cx, cy) for p in pts], w)

        self._draw_vehicle(yaw_deg)

        # Legend (top-left)
        y = 8
        for col, txt in ((self.C_GPS, 'GPS (raw)'),
                         (self.C_GT, 'Ground truth'),
                         (self.C_ESKF, 'ESKF')):
            pygame.draw.line(self.screen, col, (10, y + 7), (28, y + 7), 3)
            self.screen.blit(self.font_sm.render(txt, True, self.C_TEXT), (34, y))
            y += 16

        # HUD (bottom-left)
        gps_rmse, eskf_rmse = self.rmse
        lines = [
            (f'Speed {speed:4.1f} m/s', self.C_HUD),
            (f'GPS  RMSE {gps_rmse:5.2f} m', self.C_HUD),
            (f'ESKF RMSE {eskf_rmse:5.2f} m', self.C_HUD),
            (f'Frame {frame}/{total}', self.C_HUD),
            (f'GPS: {status}',
             self.C_OUTAGE if status == 'OUTAGE' else self.C_ACTIVE),
        ]
        y = self.SIZE - 8 - 16 * len(lines)
        for txt, col in lines:
            self.screen.blit(self.font.render(txt, True, col), (8, y))
            y += 16

        pygame.display.flip()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def retrieve_for_frame(q, frame, timeout=2.0):
    while True:
        data = q.get(timeout=timeout)
        if data.frame == frame:
            return data


def drain_queues(sensor_queues):
    for q in sensor_queues.values():
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break


def speed_of(vehicle):
    v = vehicle.get_velocity()
    return math.sqrt(v.x**2 + v.y**2 + v.z**2)


def main():
    client = carla.Client(HOST, PORT)
    client.set_timeout(60.0)
    world = client.get_world()
    original_settings = world.get_settings()

    actor_list = []
    sensor_queues = {}
    tm = None

    # -- Optional pygame window (graceful fallback) ---------------------------
    viz = None
    if HAVE_PYGAME:
        try:
            viz = TrajViz()
            print('pygame trajectory window opened (400x400).')
        except Exception as exc:
            viz = None
            print(f'pygame window unavailable ({exc}); CARLA-only mode.')
    else:
        print('pygame not installed; CARLA-only mode.')

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA
        world.apply_settings(settings)

        tm = client.get_trafficmanager(8000)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(0)

        bp_lib = world.get_blueprint_library()
        vehicle_bp = bp_lib.find(VEHICLE_BP)
        spawn_points = world.get_map().get_spawn_points()
        vehicle = world.spawn_actor(vehicle_bp, random.choice(spawn_points))
        actor_list.append(vehicle)
        vehicle.set_autopilot(True, 8000)
        tm.ignore_lights_percentage(vehicle, 100)
        tm.ignore_signs_percentage(vehicle, 100)
        tm.vehicle_percentage_speed_difference(vehicle, 50)   # 50% below speed limit (slow, easy to follow)
        print(f'Spawned {VEHICLE_BP} (id={vehicle.id}) on {world.get_map().name}')

        # GPS->metres reference (lat/lon of UE4 origin)
        geo_ref = world.get_map().transform_to_geolocation(carla.Location(0, 0, 0))
        ref_lat, ref_lon = geo_ref.latitude, geo_ref.longitude
        cos_ref = math.cos(math.radians(ref_lat))

        def gps_to_rh(lat, lon):
            """lat/lon -> right-handed metres (x east, y = -UE4_y)."""
            x = (lon - ref_lon) * cos_ref * R_LON
            y_ue4 = (lat - ref_lat) * R_LAT
            return np.array([x, -y_ue4])

        # -- Sensors (GNSS + IMU only) ----------------------------------------
        gnss_bp = bp_lib.find('sensor.other.gnss')
        gnss_bp.set_attribute('sensor_tick', '0.0')
        gnss_bp.set_attribute('noise_lat_stddev', str(GNSS_LAT_STDDEV))
        gnss_bp.set_attribute('noise_lon_stddev', str(GNSS_LON_STDDEV))
        gnss_bp.set_attribute('noise_alt_stddev', str(GNSS_ALT_STDDEV))
        gnss = world.spawn_actor(gnss_bp,
                                 carla.Transform(carla.Location(x=1.0, z=2.8)),
                                 attach_to=vehicle)
        actor_list.append(gnss)

        imu_bp = bp_lib.find('sensor.other.imu')
        imu_bp.set_attribute('sensor_tick', '0.0')
        for ax in 'xyz':
            imu_bp.set_attribute(f'noise_accel_stddev_{ax}', str(IMU_ACCEL_STDDEV))
            imu_bp.set_attribute(f'noise_gyro_stddev_{ax}', str(IMU_GYRO_STDDEV))
        imu = world.spawn_actor(imu_bp, carla.Transform(), attach_to=vehicle)
        actor_list.append(imu)

        for name, sensor in (('gnss', gnss), ('imu', imu)):
            q = queue.Queue()
            sensor.listen(q.put)
            sensor_queues[name] = q

        spectator = world.get_spectator()
        debug = world.debug

        def follow(veh):
            loc = veh.get_transform().location
            spectator.set_transform(carla.Transform(
                carla.Location(loc.x, loc.y, loc.z + SPECTATOR_HEIGHT),
                carla.Rotation(pitch=-90.0)))

        # -- Warm-up + movement check -----------------------------------------
        print(f'Warming up ({WARMUP_FRAMES} ticks)...')
        for _ in range(WARMUP_FRAMES):
            world.tick()
            drain_queues(sensor_queues)
            follow(vehicle)

        print('Checking vehicle movement (30 frames)...')
        moving = False
        for _ in range(30):
            world.tick()
            drain_queues(sensor_queues)
            follow(vehicle)
            if speed_of(vehicle) > 1.0:
                moving = True
                break

        if not moving:
            print('  Vehicle stuck -- manual throttle to unstick...')
            vehicle.set_autopilot(False, 8000)
            kick = carla.VehicleControl(throttle=0.8)
            for _ in range(40):
                vehicle.apply_control(kick)
                world.tick()
                drain_queues(sensor_queues)
                follow(vehicle)
            vehicle.set_autopilot(True, 8000)
            tm.ignore_lights_percentage(vehicle, 100)
            tm.ignore_signs_percentage(vehicle, 100)
            tm.vehicle_percentage_speed_difference(vehicle, 50)   # 50% below speed limit (slow, easy to follow)
            for _ in range(20):
                world.tick()
                drain_queues(sensor_queues)
                follow(vehicle)
        print(f'  Speed: {speed_of(vehicle):.2f} m/s')

        # -- Init filter from first GPS fix ------------------------------------
        frame = world.tick()
        gnss0 = retrieve_for_frame(sensor_queues['gnss'], frame)
        imu0 = retrieve_for_frame(sensor_queues['imu'], frame)
        follow(vehicle)

        tf0 = vehicle.get_transform()
        gps0 = gps_to_rh(gnss0.latitude, gnss0.longitude)
        f = ESKF(
            p0=np.array([gps0[0], gps0[1], tf0.location.z]),
            v0=np.zeros(3),
            q0=quat_from_yaw(-tf0.rotation.yaw * DEG),   # UE4 CW -> RH CCW
            dt=FIXED_DELTA,
            sigma_accel=IMU_ACCEL_STDDEV,
            sigma_gyro=IMU_GYRO_STDDEV,
            gps_sigma=3.0,
        )
        # last IMU sample (converted to right-handed body frame)
        last_accel = np.array([imu0.accelerometer.x, -imu0.accelerometer.y,
                               imu0.accelerometer.z])
        last_gyro = np.array([-imu0.gyroscope.x, imu0.gyroscope.y,
                              -imu0.gyroscope.z])

        # -- Main loop ----------------------------------------------------------
        print(f'Running {NUM_FRAMES} frames '
              f'(GPS update every {GPS_UPDATE_EVERY} ticks = '
              f'{1.0/(GPS_UPDATE_EVERY*FIXED_DELTA):.0f} Hz)...')

        err_sum_sq = {'gps': 0.0, 'eskf': 0.0}
        gps_rmse = eskf_rmse = 0.0

        with open(OUTPUT_CSV, 'w', newline='') as csvfile:
            csv_writer = csv.DictWriter(csvfile, fieldnames=CSV_FIELDS)
            csv_writer.writeheader()

            loop_start = time.perf_counter()
            for k in range(NUM_FRAMES):
                # --- CARLA first (priority over pygame if things get laggy) ---
                frame = world.tick()
                gnss_d = retrieve_for_frame(sensor_queues['gnss'], frame)
                imu_d = retrieve_for_frame(sensor_queues['imu'], frame)

                # ESKF: predict with previous IMU, update with current GPS at 5 Hz
                f.predict(last_accel, last_gyro)
                gps_rh = gps_to_rh(gnss_d.latitude, gnss_d.longitude)
                in_outage = ENABLE_OUTAGE and (OUTAGE_START <= k < OUTAGE_END)
                gps_updated = (k % GPS_UPDATE_EVERY == 0) and not in_outage
                if gps_updated:
                    f.update_gps(gps_rh)

                last_accel = np.array([imu_d.accelerometer.x,
                                       -imu_d.accelerometer.y,
                                       imu_d.accelerometer.z])
                last_gyro = np.array([-imu_d.gyroscope.x,
                                      imu_d.gyroscope.y,
                                      -imu_d.gyroscope.z])

                tf = vehicle.get_transform()
                loc, rot = tf.location, tf.rotation
                z_draw = loc.z + DRAW_Z_OFFSET

                # Back to UE4 coords for drawing / CSV (negate right-handed y)
                eskf_ue4 = (f.p[0], -f.p[1])
                gps_ue4 = (gps_rh[0], -gps_rh[1])

                debug.draw_point(carla.Location(loc.x, loc.y, z_draw),
                                 size=POINT_SIZE, color=COLOR_GT,
                                 life_time=TRAIL_LIFE)
                debug.draw_point(carla.Location(eskf_ue4[0], eskf_ue4[1], z_draw),
                                 size=POINT_SIZE, color=COLOR_ESKF,
                                 life_time=TRAIL_LIFE)
                if gps_updated:   # draw GPS only when the filter actually used it
                    debug.draw_point(carla.Location(gps_ue4[0], gps_ue4[1], z_draw),
                                     size=POINT_SIZE * 1.5, color=COLOR_GPS,
                                     life_time=TRAIL_LIFE)

                follow(vehicle)

                err_sum_sq['gps'] += (gps_ue4[0]-loc.x)**2 + (gps_ue4[1]-loc.y)**2
                err_sum_sq['eskf'] += (eskf_ue4[0]-loc.x)**2 + (eskf_ue4[1]-loc.y)**2
                gps_rmse = math.sqrt(err_sum_sq['gps'] / (k + 1))
                eskf_rmse = math.sqrt(err_sum_sq['eskf'] / (k + 1))

                csv_writer.writerow({
                    'frame': k,
                    'timestamp': gnss_d.timestamp,
                    'gps_lat': gnss_d.latitude,
                    'gps_lon': gnss_d.longitude,
                    'gps_alt': gnss_d.altitude,
                    'accel_x': imu_d.accelerometer.x,
                    'accel_y': imu_d.accelerometer.y,
                    'accel_z': imu_d.accelerometer.z,
                    'gyro_x': imu_d.gyroscope.x,
                    'gyro_y': imu_d.gyroscope.y,
                    'gyro_z': imu_d.gyroscope.z,
                    'gt_x': loc.x, 'gt_y': loc.y, 'gt_z': loc.z,
                    'gt_roll': rot.roll, 'gt_pitch': rot.pitch, 'gt_yaw': rot.yaw,
                    'eskf_x': eskf_ue4[0], 'eskf_y': eskf_ue4[1],
                    'gps_updated': int(gps_updated),
                })

                # --- pygame bird's-eye view last (never delays the CARLA tick) ---
                if viz is not None:
                    viz.add_gt((loc.x, loc.y))
                    viz.add_eskf((eskf_ue4[0], eskf_ue4[1]))
                    if not in_outage:
                        viz.add_gps((gps_ue4[0], gps_ue4[1]))  # no fix during outage
                    if k % HUD_UPDATE_EVERY == 0:
                        viz.set_rmse(gps_rmse, eskf_rmse)
                    if not viz.pump():        # window closed by user
                        print('  pygame window closed; finishing run.')
                        viz = None
                    else:
                        viz.render((loc.x, loc.y), rot.yaw,
                                   speed_of(vehicle), k, NUM_FRAMES,
                                   'OUTAGE' if in_outage else 'ACTIVE')

                if k % 50 == 0:
                    print(f'  [{k:3d}/{NUM_FRAMES}] speed={speed_of(vehicle):4.1f} m/s'
                          f'  gps={gps_rmse:5.2f} m  eskf={eskf_rmse:5.2f} m')

                # Pace to real time so the demo plays at ~1x (not faster than 20 Hz).
                # CARLA tick + filter + draw already happened; we only sleep the
                # leftover slack, so this never delays the simulation itself.
                if REALTIME:
                    slack = loop_start + (k + 1) * FIXED_DELTA - time.perf_counter()
                    if slack > 0:
                        time.sleep(slack)

        print(f'\n=== Live run RMSE (vs ground truth) ===')
        print(f'  GPS-only (raw 20 Hz) : {gps_rmse:.3f} m')
        print(f'  ESKF (GPS @ {1.0/(GPS_UPDATE_EVERY*FIXED_DELTA):.0f} Hz)    : '
              f'{eskf_rmse:.3f} m')
        print(f'\nCSV saved: {OUTPUT_CSV}')

    finally:
        print('Cleaning up...')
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
        if HAVE_PYGAME and pygame.get_init():
            pygame.quit()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nCancelled by user.')
        sys.exit(0)
