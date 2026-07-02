# -*- coding: utf-8 -*-
"""Cau hinh chung cho ADAS sensor fusion prototype."""

# --- CARLA server ---
CARLA_HOST = "localhost"
CARLA_PORT = 2000
CARLA_TIMEOUT = 10.0  # giay

# --- Vehicle ---
VEHICLE_BLUEPRINT = "vehicle.lincoln.mkz_2020"
SPAWN_POINT_INDEX = 0

# --- RGB camera (dung de detect - YOLO/fusion doc anh tu camera nay,
# KHONG duoc doi vi tri neu chi muon doi goc nhin hien thi) ---
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FOV = 90
CAMERA_LOCATION_X = 1.5
CAMERA_LOCATION_Z = 2.4

# --- Chase camera (chi de HIEN THI trong pygame - nhin tu phia sau xe,
# khong lien quan gi den YOLO/fusion/LidarCluster) ---
CHASE_CAMERA_LOCATION_X = -6.0
CHASE_CAMERA_LOCATION_Z = 2.5
CHASE_CAMERA_PITCH = -12

# --- Pygame window ---
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
WINDOW_TITLE = "ADAS Fusion - RGB Camera"
FPS = 30
