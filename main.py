#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Entry point cua ADAS sensor fusion prototype.

Ket noi toi CARLA server, spawn 1 xe, gan camera RGB len xe, va hien thi
hinh anh camera real-time trong mot pygame window. Lane state (lateral/
heading error) lay truc tiep tu CARLA waypoint/map API (ground truth),
khong qua computer vision. Nhan Q hoac ESC de thoat va don dep (destroy)
toan bo actor da tao.

Yeu cau: Python 3.7, khong dung asyncio.
"""

import glob
import math
import os
import random
import sys
import weakref

import config


def _ensure_carla_on_path():
    """Them file .egg cua CARLA PythonAPI vao sys.path neu chua import duoc."""
    try:
        import carla  # noqa: F401
        return
    except ImportError:
        pass

    py_tag = "%d.%d" % (sys.version_info.major, sys.version_info.minor)
    platform_tag = "win-amd64" if os.name == "nt" else "linux-x86_64"

    candidate_roots = [
        os.environ.get("CARLA_ROOT", ""),
        os.path.expanduser("~/carla"),
        "/opt/carla-simulator",
    ]

    for root in candidate_roots:
        if not root:
            continue
        pattern = os.path.join(
            root, "PythonAPI", "carla", "dist",
            "carla-*%s-%s.egg" % (py_tag, platform_tag))
        matches = glob.glob(pattern)
        if matches:
            sys.path.append(matches[0])
            return


_ensure_carla_on_path()

try:
    import carla
except ImportError:
    print("ERROR: Khong import duoc module 'carla'.")
    print("Hay kiem tra CARLA_ROOT hoac dat file .egg/.whl cua CARLA PythonAPI"
          " vao PYTHONPATH (vi du: ~/carla/PythonAPI/carla/dist/).")
    sys.exit(1)

try:
    import pygame
except ImportError:
    print("ERROR: pygame chua duoc cai dat. Chay: pip install pygame")
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    print("ERROR: numpy chua duoc cai dat. Chay: pip install numpy")
    sys.exit(1)

try:
    from perception.waypoint_lane import WaypointLane
    from perception.lidar_cluster import LidarCluster
    from perception.vehicle_detector import VehicleDetector
except ImportError as error:
    print("ERROR: Khong import duoc perception modules (%s)." % error)
    sys.exit(1)

try:
    from sensors.lidar import LidarSensor
except ImportError as error:
    print("ERROR: Khong import duoc LidarSensor (%s)." % error)
    sys.exit(1)

try:
    from control.stanley import StanleyController
    from control.mode_manager import ModeManager
    from control.acc_planner import ACCPlanner
except ImportError as error:
    print("ERROR: Khong import duoc control modules (%s)." % error)
    sys.exit(1)


# Camera intrinsics (pinhole K-matrix) suy ra tu config camera hien tai
# (1280x720, FOV 90deg) - dung de chieu waypoint 3D len anh 2D.
_CAMERA_FX = (config.CAMERA_WIDTH / 2.0) / math.tan(math.radians(config.CAMERA_FOV) / 2.0)
_CAMERA_FY = _CAMERA_FX
_CAMERA_CX = config.CAMERA_WIDTH / 2.0
_CAMERA_CY = config.CAMERA_HEIGHT / 2.0

_WAYPOINT_COLOR_BGR = (0, 255, 0)
_WAYPOINT_RADIUS = 4


def _project_location_to_pixel(location, camera_transform):
    """Chieu 1 carla.Location (world) vao pixel anh camera.

    Doi world -> camera-local qua ma tran nghich dao cua camera_transform,
    doi truc UE4 (x=forward, y=phai, z=len) sang truc chuan camera
    (x=phai, y=xuong, z=forward), roi chieu pinhole bang K-matrix.

    Tra ve (px, py) int, hoac None neu diem nam sau camera hoac ngoai
    khung hinh.
    """
    world_to_camera = np.array(camera_transform.get_inverse_matrix())
    point_world = np.array([location.x, location.y, location.z, 1.0])
    point_camera = world_to_camera.dot(point_world)

    cam_x, cam_y, cam_z = point_camera[1], -point_camera[2], point_camera[0]
    if cam_z <= 0.0:
        return None  # phia sau camera

    px = (_CAMERA_FX * cam_x) / cam_z + _CAMERA_CX
    py = (_CAMERA_FY * cam_y) / cam_z + _CAMERA_CY

    if not (0 <= px < config.CAMERA_WIDTH and 0 <= py < config.CAMERA_HEIGHT):
        return None  # ngoai khung hinh

    return int(round(px)), int(round(py))


class CameraManager(object):
    """Spawn 2 camera RGB tach biet:
    - self.sensor: camera "detect" (gan truoc kinh lai, vi tri KHONG doi)
      - day la camera duy nhat VehicleDetector/YOLO va LidarCluster fusion
      su dung, giu nguyen de khong lam sai lech ket qua nhan dien.
    - self.display_sensor: camera "chase" (nhin tu phia sau xe), CHI dung
      de hien thi len pygame window + ve waypoint overlay. Khong lien
      quan gi den YOLO/fusion."""

    def __init__(self, vehicle, world, vehicle_detector=None):
        self.surface = None
        self.sensor = None
        self.display_sensor = None
        self.vehicle_detector = vehicle_detector

        blueprint_library = world.get_blueprint_library()
        camera_bp = blueprint_library.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(config.CAMERA_WIDTH))
        camera_bp.set_attribute("image_size_y", str(config.CAMERA_HEIGHT))
        camera_bp.set_attribute("fov", str(config.CAMERA_FOV))

        camera_transform = carla.Transform(
            carla.Location(x=config.CAMERA_LOCATION_X, z=config.CAMERA_LOCATION_Z),
            carla.Rotation(pitch=-10))

        self.sensor = world.spawn_actor(
            camera_bp, camera_transform, attach_to=vehicle)

        # Camera chase - dung LAI blueprint (cung do phan giai/FOV) nhung
        # gan phia sau + tren xe, nhin ve phia truoc, chi de hien thi.
        chase_transform = carla.Transform(
            carla.Location(x=config.CHASE_CAMERA_LOCATION_X, z=config.CHASE_CAMERA_LOCATION_Z),
            carla.Rotation(pitch=config.CHASE_CAMERA_PITCH))
        self.display_sensor = world.spawn_actor(
            camera_bp, chase_transform, attach_to=vehicle)

        # weakref de tranh circular reference giua sensor callback va self.
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda image: CameraManager._on_detect_image(weak_self, image))
        self.display_sensor.listen(lambda image: CameraManager._on_display_image(weak_self, image))

    @staticmethod
    def _on_detect_image(weak_self, image):
        """Callback cua camera detect - CHI feed YOLO/fusion, khong dung
        de hien thi (xem _on_display_image ben duoi)."""
        self = weak_self()
        if self is None or self.vehicle_detector is None:
            return
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3]   # bo alpha channel
        array = array[:, :, ::-1]  # BGRA -> RGB
        self.vehicle_detector.submit_frame(array)

    @staticmethod
    def _on_display_image(weak_self, image):
        """Callback cua camera chase - dung de dung pygame surface hien
        thi len man hinh."""
        self = weak_self()
        if self is None:
            return
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3]   # bo alpha channel
        array = array[:, :, ::-1]  # BGRA -> RGB
        self.surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))

    def render(self, display):
        if self.surface is not None:
            display.blit(self.surface, (0, 0))

    def draw_waypoint_overlay(self, display, locations):
        """Ve circle xanh la tai vi tri cac waypoint (world Location)
        sau khi chieu vao mat phang anh camera CHASE (camera dang hien
        thi), khong phai camera detect."""
        if self.display_sensor is None:
            return
        camera_transform = self.display_sensor.get_transform()
        for location in locations:
            pixel = _project_location_to_pixel(location, camera_transform)
            if pixel is not None:
                pygame.draw.circle(display, _WAYPOINT_COLOR_BGR, pixel, _WAYPOINT_RADIUS)

    def destroy(self):
        if self.sensor is not None:
            self.sensor.stop()
            self.sensor.destroy()
            self.sensor = None
        if self.display_sensor is not None:
            self.display_sensor.stop()
            self.display_sensor.destroy()
            self.display_sensor = None


def render_hud(display, font, clock, world, mode_name,
               lateral_error, heading_error_deg, speed_kmh,
               npc_vehicle_count,
               acc_mode, front_distance, tl_state):
    """Ve overlay 10 dong (FPS / Map / Mode / Lateral / Heading / Speed /
    NPC / ACC / Dist / Light / Controls) o goc tren-trai, chu trang tren
    nen den mo de de doc."""
    dist_str = "Dist: %.1fm" % front_distance if front_distance is not None else "Dist: --"

    lines = [
        "FPS: %.0f" % clock.get_fps(),
        "Map: %s" % world.get_map().name,
        "Mode: %s" % mode_name,
        "Lateral: %.2fm" % lateral_error,
        "Heading: %.1fdeg" % heading_error_deg,
        "Speed: %.1fkm/h" % speed_kmh,
        "NPC: %d vehicles" % npc_vehicle_count,
        "ACC: %s" % acc_mode,
        dist_str,
        "Light: %s" % tl_state,
        "Controls: W/S/A/D Space M",
    ]

    line_surfaces = [font.render(line, True, (255, 255, 255)) for line in lines]
    line_height = font.get_linesize()
    padding = 6

    panel_width = max(surf.get_width() for surf in line_surfaces) + 2 * padding
    panel_height = line_height * len(line_surfaces) + 2 * padding

    panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 160))
    display.blit(panel, (0, 0))

    for i, surf in enumerate(line_surfaces):
        display.blit(surf, (padding, padding + i * line_height))


def connect_to_carla():
    """Ket noi toi CARLA server. Tra ve (client, world).

    Nem RuntimeError neu khong ket noi duoc (vi du CARLA server chua chay).
    """
    client = carla.Client(config.CARLA_HOST, config.CARLA_PORT)
    client.set_timeout(config.CARLA_TIMEOUT)
    world = client.get_world()
    return client, world


def enable_stable_physics_substepping(world):
    """Bat physics substepping cho world (doc lap voi sync/async mode).

    Khong bat substepping, vehicle physics co the khong on dinh khi co
    nhieu xe NPC cung luc (xe rung/leo via he) vi UE4 physics engine can
    step nho hon de tinh dung collision/suspension. Tra ve settings GOC
    de goi lai o finally block va tra world ve trang thai truoc do.
    """
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.substepping = True
    settings.max_substep_delta_time = 0.01
    settings.max_substeps = 10
    world.apply_settings(settings)
    return original_settings


def spawn_vehicle(world):
    """Spawn xe vehicle.lincoln.mkz_2020. Shuffle toan bo spawn point cua
    map va thu lan luot tung diem den khi thanh cong (thay cho danh sach
    candidate co dinh truoc do)."""
    blueprint_library = world.get_blueprint_library()
    vehicle_bp = blueprint_library.find(config.VEHICLE_BLUEPRINT)

    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("Map hien tai khong co spawn point nao.")

    random.shuffle(spawn_points)

    vehicle = None
    for sp in spawn_points:
        vehicle = world.try_spawn_actor(vehicle_bp, sp)
        if vehicle is not None:
            print("Spawn ego vehicle thanh cong tai x=%.1f y=%.1f." % (sp.location.x, sp.location.y))
            break

    if vehicle is None:
        raise RuntimeError(
            "Khong spawn duoc xe tai bat ky spawn point nao trong %d diem." % len(spawn_points))

    return vehicle


# --------------------------------------------------------------------------
# Spawn traffic (NPC vehicle) - copy y nguyen pattern tu
# PythonAPI/examples/generate_traffic.py (doc o ~/carla), chi them filter
# loai bo spawn point qua gan ego vehicle. Dung lai `random` chuan (da
# import o dau file) thay vi `from numpy import random` nhu ban goc, vi
# numpy.random.choice tren list object (blueprint) khong on dinh giua cac
# ban numpy - hanh vi shuffle/choice cho list thi 2 ben tuong duong.
# --------------------------------------------------------------------------

TRAFFIC_MANAGER_PORT = 8000
MIN_SPAWN_DISTANCE_FROM_EGO = 30.0  # met
MIN_INTER_VEHICLE_SPAWN_DISTANCE = 8.0  # met, tranh 2 NPC spawn de/chong len nhau


def _get_traffic_vehicle_blueprints(world):
    """Filter blueprint xe NPC dung pattern --safe cua generate_traffic.py:
    chi giu base_type == 'car' (loai bo xe may/xe dap), sap xep theo id."""
    blueprints = world.get_blueprint_library().filter("vehicle.*")
    blueprints = [bp for bp in blueprints if bp.get_attribute("base_type") == "car"]
    blueprints = sorted(blueprints, key=lambda bp: bp.id)
    return blueprints


def _select_spaced_spawn_points(spawn_points, num_vehicles):
    """Chon toi da `num_vehicles` diem tu `spawn_points` (da shuffle) sao
    cho moi diem chon cach TAT CA diem da chon truoc do it nhat
    MIN_INTER_VEHICLE_SPAWN_DISTANCE. Tranh 2 NPC spawn de/chong len
    nhau roi va cham ngay luc spawn, van ra ngoai via he."""
    selected = []
    for sp in spawn_points:
        if len(selected) >= num_vehicles:
            break
        if all(sp.location.distance(chosen.location) >= MIN_INTER_VEHICLE_SPAWN_DISTANCE
               for chosen in selected):
            selected.append(sp)
    return selected


def _spawn_traffic_vehicles(client, world, ego_vehicle, traffic_manager, num_vehicles):
    """Spawn `num_vehicles` xe NPC, copy y nguyen pattern tu
    generate_traffic.py: SpawnActor(...).then(SetAutopilot(FutureActor,
    True, tm_port)) trong 1 batch duy nhat. Loai bo spawn point trong
    ban kinh MIN_SPAWN_DISTANCE_FROM_EGO quanh ego_vehicle truoc khi
    shuffle/chon, tranh spawn NPC de len ego. Sau do chon tiep sao cho
    cac NPC cung khong spawn de len nhau (xem _select_spaced_spawn_points).

    Tra ve list actor_id (int) da spawn thanh cong.
    """
    blueprints = _get_traffic_vehicle_blueprints(world)
    if not blueprints:
        print("Khong tim duoc vehicle blueprint nao phu hop de spawn traffic.")
        return []

    spawn_points = world.get_map().get_spawn_points()
    ego_location = ego_vehicle.get_location()
    spawn_points = [
        sp for sp in spawn_points
        if sp.location.distance(ego_location) >= MIN_SPAWN_DISTANCE_FROM_EGO
    ]
    random.shuffle(spawn_points)

    spawn_points = _select_spaced_spawn_points(spawn_points, num_vehicles)
    number_of_spawn_points = len(spawn_points)
    if num_vehicles > number_of_spawn_points:
        print("Yeu cau %d xe nhung chi co %d spawn point hop le (sau khi loai "
              "diem gan ego va diem qua sat NPC khac), giam xuong %d." % (
                  num_vehicles, number_of_spawn_points, number_of_spawn_points))
        num_vehicles = number_of_spawn_points

    spawn_actor = carla.command.SpawnActor
    set_autopilot = carla.command.SetAutopilot
    future_actor = carla.command.FutureActor

    batch = []
    for n, transform in enumerate(spawn_points):
        if n >= num_vehicles:
            break
        blueprint = random.choice(blueprints)
        if blueprint.has_attribute("color"):
            color = random.choice(blueprint.get_attribute("color").recommended_values)
            blueprint.set_attribute("color", color)
        if blueprint.has_attribute("driver_id"):
            driver_id = random.choice(blueprint.get_attribute("driver_id").recommended_values)
            blueprint.set_attribute("driver_id", driver_id)
        blueprint.set_attribute("role_name", "autopilot")

        # Spawn va dat autopilot trong CUNG 1 lenh batch (FutureActor =
        # actor se duoc tao boi SpawnActor ngay truoc do trong chain nay).
        batch.append(spawn_actor(blueprint, transform).then(
            set_autopilot(future_actor, True, traffic_manager.get_port())))

    vehicle_ids = []
    for response in client.apply_batch_sync(batch, False):
        if response.error:
            print("Spawn NPC vehicle loi: %s" % response.error)
        else:
            vehicle_ids.append(response.actor_id)

    print("Da spawn %d/%d NPC vehicle, autopilot ON." % (len(vehicle_ids), num_vehicles))
    return vehicle_ids


def spawn_traffic(client, world, ego_vehicle, num_vehicles=20):
    """Spawn NPC traffic (vehicle autopilot), copy y nguyen pattern tu
    PythonAPI/examples/generate_traffic.py.

    Tra ve vehicle_ids: list actor_id (int) cua NPC vehicle.
    """
    traffic_manager = client.get_trafficmanager(TRAFFIC_MANAGER_PORT)
    traffic_manager.set_global_distance_to_leading_vehicle(2.5)
    # Hybrid physics: NPC o xa ego chi "teleport" theo waypoint (khong tinh
    # physics day du) - giam tai va tranh cac xe o xa bi mat on dinh physics
    # (--hybrid option cua generate_traffic.py).
    traffic_manager.set_hybrid_physics_mode(True)
    traffic_manager.set_hybrid_physics_radius(70.0)
    # NPC chay cham hon toc do gioi han - tuong tu
    # traffic_manager.global_percentage_speed_difference o cuoi
    # generate_traffic.py. Giam tu 30% xuong 10% (2026-07-02, theo yeu cau
    # tang toc NPC) - van giu 1 chut du de tranh rui ro va cham/leo via he
    # o giao lo, nhung nhanh hon dang ke so truoc.
    traffic_manager.global_percentage_speed_difference(10.0)
    # Khong dung synchronous mode vi game_loop() khong tu goi world.tick().
    traffic_manager.set_synchronous_mode(False)

    return _spawn_traffic_vehicles(client, world, ego_vehicle, traffic_manager, num_vehicles)


def get_traffic_light_state(vehicle, world):
    """Tra ve 'RED'/'YELLOW'/'GREEN' dua tren den giao thong ma ego
    vehicle dang doi mat (neu co)."""
    if vehicle.is_at_traffic_light():
        tl = vehicle.get_traffic_light()
        if tl is not None:
            state = tl.get_state()
            if state == carla.TrafficLightState.Red:
                return "RED"
            if state == carla.TrafficLightState.Yellow:
                return "YELLOW"
    return "GREEN"


def game_loop():
    pygame.init()
    pygame.font.init()
    pygame.display.set_caption(config.WINDOW_TITLE)
    display = pygame.display.set_mode(
        (config.WINDOW_WIDTH, config.WINDOW_HEIGHT),
        pygame.HWSURFACE | pygame.DOUBLEBUF)
    display.fill((0, 0, 0))
    pygame.display.flip()

    try:
        client, world = connect_to_carla()
    except RuntimeError as error:
        print("=" * 60)
        print("KHONG KET NOI DUOC TOI CARLA SERVER (%s:%d)." % (
            config.CARLA_HOST, config.CARLA_PORT))
        print("Hay chac chan CarlaUE4 / CARLA server dang chay roi moi chay lai script nay.")
        print("Chi tiet loi: %s" % error)
        print("=" * 60)
        pygame.quit()
        sys.exit(1)

    vehicle = None
    camera_manager = None
    lidar_sensor = None
    vehicle_detector = None
    npc_vehicle_ids = []
    original_world_settings = None

    try:
        original_world_settings = enable_stable_physics_substepping(world)

        vehicle = spawn_vehicle(world)

        # client da co tu connect_to_carla(), dung lai luon cho traffic
        # (khong can tao ket noi moi).
        npc_vehicle_ids = spawn_traffic(client, world, vehicle, num_vehicles=20)
        npc_vehicle_count = len(npc_vehicle_ids)

        try:
            vehicle_detector = VehicleDetector(
                os.path.join(os.path.dirname(__file__), "models", "yolov8n.pt"))
        except Exception as error:  # ultralytics/torch/CUDA khong san sang
            print("CANH BAO: khong khoi tao duoc VehicleDetector (%s). "
                  "Chay tiep KHONG co camera fusion (thuan LiDAR hinh hoc)." % error)
            vehicle_detector = None

        waypoint_lane = WaypointLane(world, vehicle)
        camera_manager = CameraManager(vehicle, world, vehicle_detector)

        lidar_cluster = LidarCluster(waypoint_lane=waypoint_lane)
        acc_planner = ACCPlanner()
        lidar_sensor = LidarSensor(world, vehicle, lambda data: lidar_cluster.process(data))
        # LidarCluster can .sensor cua ca lidar_sensor va camera_manager de
        # chieu diem LiDAR len anh camera (fusion voi YOLO) - chi gan duoc
        # SAU KHI lidar_sensor da spawn xong (LidarCluster.process() lai la
        # callback duoc truyen VAO luc tao lidar_sensor, nen phai wire sau).
        lidar_cluster.lidar_sensor = lidar_sensor.sensor
        lidar_cluster.camera_sensor = camera_manager.sensor
        lidar_cluster.vehicle_detector = vehicle_detector

        stanley_controller = StanleyController()
        mode_manager = ModeManager(vehicle, stanley_controller, acc_planner, waypoint_lane)

        hud_font = pygame.font.SysFont("monospace", 18)

        clock = pygame.time.Clock()
        running = True
        while running:
            dt = clock.tick(config.FPS) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_m:
                        mode_manager.toggle_mode()

            keys = pygame.key.get_pressed()
            lane_state = waypoint_lane.get_lane_state()
            lidar_result = lidar_cluster.get_result()
            front_distance = lidar_result["front_distance"]
            left_lane_clear = lidar_result["left_lane_clear"]
            right_lane_clear = lidar_result["right_lane_clear"]
            narrow_gap_clearance = lidar_result["narrow_gap_clearance"]
            tl_state = get_traffic_light_state(vehicle, world)

            vehicle_control = mode_manager.update(
                keys, lane_state, dt, front_distance,
                left_lane_clear, right_lane_clear, tl_state, narrow_gap_clearance)
            vehicle.apply_control(vehicle_control)

            waypoints = waypoint_lane.get_debug_waypoints()

            camera_manager.render(display)
            camera_manager.draw_waypoint_overlay(display, waypoints)

            speed_kmh = vehicle.get_velocity().length() * 3.6
            heading_error_deg = math.degrees(lane_state["heading_error"])

            # Doc lai tu mode_manager (khong goi acc_planner.compute() rieng
            # nua) de HUD phan anh dung mode/khoang cach SAU khi da bi ghi
            # de boi cac fix trong update() (false FOLLOW, den do...).
            render_hud(
                display, hud_font, clock, world, mode_manager.current_mode_name,
                lane_state["lateral_error"], heading_error_deg, speed_kmh,
                npc_vehicle_count,
                mode_manager.last_acc_mode, mode_manager.last_front_distance,
                tl_state)

            pygame.display.flip()

    except RuntimeError as error:
        print("Loi khi giao tiep voi CARLA: %s" % error)

    finally:
        print("Dang don dep actors...")
        if vehicle_detector is not None:
            vehicle_detector.stop()
        if lidar_sensor is not None:
            lidar_sensor.destroy()
        if camera_manager is not None:
            camera_manager.destroy()
        if vehicle is not None:
            vehicle.destroy()

        # Cleanup NPC - copy y nguyen pattern tu generate_traffic.py.
        if npc_vehicle_ids:
            print("Dang xoa %d NPC vehicle..." % len(npc_vehicle_ids))
            client.apply_batch([carla.command.DestroyActor(x) for x in npc_vehicle_ids])

        if original_world_settings is not None:
            world.apply_settings(original_world_settings)

        pygame.quit()
        print("Da thoat sach.")


def main():
    try:
        game_loop()
    except KeyboardInterrupt:
        print("\nDa nhan Ctrl+C, dang thoat...")


if __name__ == "__main__":
    main()
