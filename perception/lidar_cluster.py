# -*- coding: utf-8 -*-
"""LidarCluster: loc point cloud LiDAR phia truoc xe va clustering don
gian theo khoang cach x de tim vat can gan nhat + danh sach object.

Neu duoc cung cap lidar_sensor/camera_sensor/vehicle_detector, se fuse
them YOLO (camera) de loai cac diem KHONG phai xe (via he, dai phan
cach, hang rao cay) khoi front-obstacle va side-lane-clear - xem
VehicleDetector trong perception/vehicle_detector.py."""

import math
import threading

import numpy as np

import config


class LidarCluster:
    """Xu ly raw point cloud tu LidarSensor, tra ve front_distance + list
    object (clustering don gian bang histogram theo x)."""

    # Filter: chi giu diem phia truoc, trong range, trong 1 lan duong,
    # va loai mat duong/diem qua cao.
    MIN_X = 1.0
    MAX_X = 50.0
    # Bang dung day (~lane width/2) de KHONG chong lan voi LEFT/RIGHT_LANE_Y_MIN
    # (2.0) ben duoi - truoc la 4.0, qua rong nen bat luon xe o lane ke ben/
    # nguoc chieu lam vat can "phia truoc", gay AEB sai voi xe di nguoc chieu
    # sat lane ben canh. Day la ban "canh bao le" - vat trong day nhung
    # ngoai PATH_HALF_WIDTH duoc bao qua narrow_gap_clearance (xem duoi),
    # KHONG lam xe dung han.
    MAX_ABS_Y = 2.0
    MIN_Z = -1.5
    MAX_Z = 2.5

    # "Hanh lang duong di that su" cua xe - vat trong day chan thang
    # duong di, chac chan can FOLLOW/AEB. Be rong xe (vehicle.lincoln.mkz_2020)
    # ~1.86m -> EGO_HALF_WIDTH ~0.95m, + PATH_CLEARANCE_MARGIN (guong, sai so
    # lane-keeping). Vat ngoai hanh lang nay nhung van trong MAX_ABS_Y (vd
    # dai phan cach/NPC sat mep lane) khong con bi tinh la "chan truoc" nua
    # (truoc day front_distance dung ca MAX_ABS_Y=2.0, qua rong so voi be
    # rong xe that, khien xe dung han truoc ca nhung khe hep van du rong
    # de lach qua).
    EGO_HALF_WIDTH = 0.95
    PATH_CLEARANCE_MARGIN = 0.35
    PATH_HALF_WIDTH = EGO_HALF_WIDTH + PATH_CLEARANCE_MARGIN

    CLUSTER_BINS = 10
    CLUSTER_RANGE = (1.0, 50.0)

    # Nguong de quyet dinh co can kiem tra lane 2 ben hay khong. Gia tri
    # nay co y nghia giong ACCPlanner.FOLLOW_DISTANCE nhung khai bao rieng
    # o day vi perception khong nen phu thuoc nguoc vao control.
    #
    # KHOI PHUC 2026-07-02: tung bo dieu kien nay (luon kiem tra that moi
    # frame) voi ly do "gia tri True mac dinh khong dang tin cho tinh
    # nang doi lane som". Nhung SIDE_LANE_MAX_X (13m) KHONG co can duoi
    # theo x (kiem tra ca phia SAU xe, khong chi phia truoc) - kiem tra
    # LIEN TUC (moi frame, ke ca luc dang CRUISE binh thuong) trong giao
    # thong mat do vua phai gan nhu LUON tim thay 1 xe nao do trong pham
    # vi do, khien left/right_lane_clear gan nhu luon la False -> lane
    # change KHONG con kich hoat duoc trong bat ky hoan canh nao (regression
    # nghiem trong hon ca bug goc). Khoi phuc lai dieu kien chan nay.
    #
    # Da thu nang len 18.0 (2026-07-02, lan 2) de khop hysteresis cua
    # ACCPlanner (FOLLOW_EXIT_MARGIN=3.0) - nhung bi yeu cau khoi phuc lai
    # 15.0 ngay (chua kip xac nhan ket qua thuc te truoc khi ket thuc
    # session). GIU NGUYEN 15.0 - khong tu y doi lai 18.0 neu chua duoc
    # xac nhan.
    FOLLOW_DISTANCE = 15.0

    # Quy uoc y trong CARLA co the doi dau tuy map (lane phai/trai khac
    # nhau giua cac map, vd Town10HD la left-hand traffic) nen kiem tra
    # ca 2 ben thay vi gia dinh y am luon la lane trai.
    LEFT_LANE_Y_MIN = -6.0
    LEFT_LANE_Y_MAX = -2.0
    RIGHT_LANE_Y_MIN = 2.0
    RIGHT_LANE_Y_MAX = 6.0
    # Lich su: 30.0 -> 15.0 -> 10.0 (qua chat, tu choi ca khe ho nguoi
    # dung thay van du de lach qua) -> 13.0. Day la nguong AN TOAN quyet
    # dinh "lane co du trong de doi khong" - xe trong pham vi nay o lane
    # dich se chan viec doi lane.
    SIDE_LANE_MAX_X = 13.0

    # So waypoint lay ve de dung hanh lang lane hien tai (xem
    # _compute_lane_corridor_mask) - moi diem cach nhau 2m, 8 diem = ~16m
    # phia truoc, du cho FOLLOW_DISTANCE (15m, hoac 18m luc dang hysteresis).
    LANE_CORRIDOR_NUM_WAYPOINTS = 8
    LANE_CORRIDOR_SPACING = 2.0

    def __init__(self, lidar_sensor=None, camera_sensor=None, vehicle_detector=None,
                 waypoint_lane=None):
        """lidar_sensor/camera_sensor: carla.Actor (dung .get_transform()
        moi frame de chieu diem LiDAR len anh camera hoac the gioi).
        vehicle_detector: VehicleDetector, cung cap bounding box xe tu
        YOLO. waypoint_lane: WaypointLane, dung de lay hanh lang lane
        HIEN TAI cua xe (bam theo khuc cua thuc te qua ban do, xem
        _compute_lane_corridor_mask) thay vi 1 dai thang co dinh theo
        than xe. Neu bat ky cai nao la None (mac dinh), phan tinh nang
        tuong ung bi tat, hoat dong y het truoc day (thuan LiDAR hinh
        hoc/dai thang)."""
        self.last_result = {
            "front_distance": None,
            "objects": [],
            "left_lane_clear": True,
            "right_lane_clear": True,
            "narrow_gap_clearance": None,
        }
        self.lock = threading.Lock()

        self.lidar_sensor = lidar_sensor
        self.camera_sensor = camera_sensor
        self.vehicle_detector = vehicle_detector
        self.waypoint_lane = waypoint_lane

        self._FX = (config.CAMERA_WIDTH / 2.0) / math.tan(math.radians(config.CAMERA_FOV) / 2.0)
        self._FY = self._FX
        self._CX = config.CAMERA_WIDTH / 2.0
        self._CY = config.CAMERA_HEIGHT / 2.0

        # --- DEBUG TAM THOI: theo doi hanh lang lane co "nhay" bat thuong
        # khong (nghi van re trai o giao lo bi giat do get_debug_waypoints()
        # lay nham nhanh re khac nhau giua cac frame). Xoa sau khi tim ra
        # nguyen nhan. ---
        self._debug_last_corridor_end = None
        self._debug_corridor_jump_threshold = 3.0  # met

    def process(self, point_cloud_raw):
        """Callback cho LidarSensor.listen(). point_cloud_raw:
        carla.LidarMeasurement (co .raw_data dang float32 [x,y,z,intensity])."""
        points = np.frombuffer(point_cloud_raw.raw_data, dtype=np.float32)
        points = points.reshape(-1, 4)

        xs, ys, zs = points[:, 0], points[:, 1], points[:, 2]
        vehicle_mask = self._compute_vehicle_mask(xs, ys, zs)

        base_mask = (
            (xs > self.MIN_X) & (xs < self.MAX_X) &
            (zs > self.MIN_Z) & (zs < self.MAX_Z) &
            vehicle_mask
        )

        # Hanh lang duong di that su - vat o day moi tinh la "chan
        # truoc", dung cho front_distance/FOLLOW/AEB. Uu tien dung
        # hanh lang bam theo LANE THUC TE qua waypoint/ban do (cong theo
        # khuc cua that, xem _compute_lane_corridor_mask) - fallback ve
        # dai thang co dinh |y| < PATH_HALF_WIDTH theo than xe neu khong
        # co waypoint_lane (vd chua wire xong, hoac tat tinh nang nay).
        lane_corridor_mask = self._compute_lane_corridor_mask(xs, ys, zs)
        if lane_corridor_mask is not None:
            path_mask = base_mask & lane_corridor_mask
        else:
            path_mask = base_mask & (np.abs(ys) < self.PATH_HALF_WIDTH)
        xs_path = xs[path_mask]
        ys_path = ys[path_mask]

        if xs_path.size == 0:
            front_distance = None
            objects = []
        else:
            front_distance = float(np.min(xs_path))
            objects = self._cluster(xs_path, ys_path)

        # Vung "canh bao khe hep": vat NGOAI hanh lang duong di nhung van
        # trong MAX_ABS_Y (vd dai phan cach/NPC sat mep lane) - khong chan
        # duong nhung gan, bao qua narrow_gap_clearance de ACCPlanner
        # quyet dinh giam toc di qua can than (CAUTION) thay vi dung han.
        edge_mask = base_mask & (np.abs(ys) >= self.PATH_HALF_WIDTH) & (np.abs(ys) < self.MAX_ABS_Y)
        ys_edge = ys[edge_mask]
        if ys_edge.size == 0:
            narrow_gap_clearance = None
        else:
            narrow_gap_clearance = float(np.min(np.abs(ys_edge)) - self.EGO_HALF_WIDTH)

        left_lane_clear = self._check_side_lane_clear(
            xs, ys, vehicle_mask, front_distance, self.LEFT_LANE_Y_MIN, self.LEFT_LANE_Y_MAX)
        right_lane_clear = self._check_side_lane_clear(
            xs, ys, vehicle_mask, front_distance, self.RIGHT_LANE_Y_MIN, self.RIGHT_LANE_Y_MAX)
        result = {
            "front_distance": front_distance,
            "objects": objects,
            "left_lane_clear": left_lane_clear,
            "right_lane_clear": right_lane_clear,
            "narrow_gap_clearance": narrow_gap_clearance,
        }

        with self.lock:
            self.last_result = result

    def _compute_vehicle_mask(self, xs, ys, zs):
        """Tra ve mang bool (cung do dai xs) danh dau diem nao DUOC XAC
        NHAN la xe qua YOLO tren anh camera hien tai.

        Fail-open (tra ve tat ca True, giu nguyen hanh vi thuan LiDAR
        hinh hoc) neu: khong co du lidar_sensor/camera_sensor/
        vehicle_detector, HOAC detector chua chay xong lan nao
        (get_last_boxes() tra ve None - dang warm-up).

        Neu detector DA chay it nhat 1 lan (ke ca tra ve [] - khong thay
        xe nao) thi TIN camera: chi diem roi vao 1 bounding box moi
        duoc coi la xe, cac diem con lai (vd via he/dai phan cach/hang
        rao) bi loai khoi front-obstacle va side-lane-clear."""
        if self.lidar_sensor is None or self.camera_sensor is None or self.vehicle_detector is None:
            return np.ones(len(xs), dtype=bool)

        boxes = self.vehicle_detector.get_last_boxes()
        if boxes is None:
            return np.ones(len(xs), dtype=bool)

        u, v, valid = self._project_to_camera(xs, ys, zs)
        vehicle_mask = np.zeros(len(xs), dtype=bool)
        for x1, y1, x2, y2 in boxes:
            vehicle_mask |= valid & (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
        return vehicle_mask

    def _project_to_camera(self, xs, ys, zs):
        """Chieu diem LiDAR (local sensor frame) len pixel camera hien
        tai: lidar -> world -> camera -> K, giong het
        main.py._project_location_to_pixel() va
        ~/carla/my_fusion/fusion.py. Tra ve (u, v, valid) - valid=False
        nghia la diem o sau camera, khong chieu duoc."""
        lidar_to_world = np.array(self.lidar_sensor.get_transform().get_matrix())
        local = np.vstack([xs, ys, zs, np.ones_like(xs)])
        world_points = lidar_to_world.dot(local)

        world_to_camera = np.array(self.camera_sensor.get_transform().get_inverse_matrix())
        camera_points = world_to_camera.dot(world_points)

        # UE4 (x=forward, y=phai, z=len) -> truc chuan camera (x=phai,
        # y=xuong, z=forward).
        cam_x, cam_y, cam_z = camera_points[1], -camera_points[2], camera_points[0]
        valid = cam_z > 0

        with np.errstate(divide="ignore", invalid="ignore"):
            u = self._FX * cam_x / cam_z + self._CX
            v = self._FY * cam_y / cam_z + self._CY

        return u, v, valid

    def _compute_lane_corridor_mask(self, xs, ys, zs):
        """Tra ve mask (cung do dai xs) danh dau diem nao THUC SU nam
        trong hanh lang LANE HIEN TAI cua xe, bam theo waypoint/ban do -
        thay vi 1 dai thang co dinh theo than xe (|y| < PATH_HALF_WIDTH).

        Tai sao can: dai thang co dinh (theo he toa do cam bien, gan
        chat voi than xe) chi dung khi duong THANG. O khuc cua, lane
        thuc te be cong theo ban do nhung dai kiem tra van thang theo
        huong xe dang chi tai khoanh khac do -> xe o LANE KE BEN (trong
        doan cua) co the roi vao dai "thang phia truoc" (bi tinh nham la
        chan duong), con xe o DUNG lane minh nhung xa hon theo khuc cua
        co the lai roi ra ngoai dai (bi bo sot). Dung waypoint (ground
        truth CARLA map) de xac dinh dung hanh lang cong theo khuc cua
        that.

        Tra ve None (fail-open, goi noi dung se fallback ve dai thang cu)
        neu khong co waypoint_lane/lidar_sensor, hoac khong lay duoc it
        nhat 2 waypoint phia truoc (vd cuoi duong)."""
        if self.waypoint_lane is None or self.lidar_sensor is None:
            return None

        corridor_locations = self.waypoint_lane.get_debug_waypoints(
            num=self.LANE_CORRIDOR_NUM_WAYPOINTS, spacing=self.LANE_CORRIDOR_SPACING)

        # --- DEBUG TAM THOI: kiem tra corridor co "nhay" bat thuong giua 2
        # lan lien tiep khong - nghi van get_debug_waypoints() (dung
        # waypoint.next() lap lai, lay [0]) lay nham nhanh re khac nhau tai
        # giao lo, gay front-corridor chap chon luc re trai. Xoa sau khi
        # tim ra nguyen nhan. ---
        if len(corridor_locations) < 2:
            print("[DEBUG] CORRIDOR FALLBACK: chi lay duoc %d/%d waypoint, "
                  "fallback ve dai thang co dinh" % (
                      len(corridor_locations), self.LANE_CORRIDOR_NUM_WAYPOINTS))
        else:
            end_point = corridor_locations[-1]
            if self._debug_last_corridor_end is not None:
                jump = ((end_point.x - self._debug_last_corridor_end.x) ** 2 +
                        (end_point.y - self._debug_last_corridor_end.y) ** 2) ** 0.5
                if jump > self._debug_corridor_jump_threshold:
                    print("[DEBUG] CORRIDOR JUMP: %.1fm | diem cuoi corridor (%.1f,%.1f) -> "
                          "(%.1f,%.1f) | so waypoint lay duoc=%d/%d" % (
                              jump, self._debug_last_corridor_end.x, self._debug_last_corridor_end.y,
                              end_point.x, end_point.y, len(corridor_locations),
                              self.LANE_CORRIDOR_NUM_WAYPOINTS))
            self._debug_last_corridor_end = end_point

        if len(corridor_locations) < 2:
            return None

        # Chieu diem LiDAR (local sensor frame) sang toa do THE GIOI (chi
        # can buoc dau cua _project_to_camera, khong can chieu tiep len
        # anh camera).
        lidar_to_world = np.array(self.lidar_sensor.get_transform().get_matrix())
        local = np.vstack([xs, ys, zs, np.ones_like(xs)])
        world_points = lidar_to_world.dot(local)
        points_xy = world_points[:2].T  # (N, 2)

        corridor_xy = np.array([[loc.x, loc.y] for loc in corridor_locations])  # (K, 2)

        # Khoang cach nho nhat tu moi diem toi CA CHUOI doan thang noi
        # cac waypoint lien tiep (point-to-segment, vector hoa) - K nho
        # (~8) nen vong lap Python o day khong dang ke ve hieu nang.
        min_dist = np.full(len(xs), np.inf)
        for i in range(len(corridor_xy) - 1):
            a = corridor_xy[i]
            b = corridor_xy[i + 1]
            ab = b - a
            ab_len_sq = float(np.dot(ab, ab))
            if ab_len_sq < 1e-6:
                continue
            ap = points_xy - a
            t = np.clip((ap @ ab) / ab_len_sq, 0.0, 1.0)
            closest = a + t[:, None] * ab
            dist = np.linalg.norm(points_xy - closest, axis=1)
            min_dist = np.minimum(min_dist, dist)

        return min_dist < self.PATH_HALF_WIDTH

    def _check_side_lane_clear(self, xs, ys, vehicle_mask, front_distance, y_min, y_max):
        """Chi kiem tra khi dang can bam theo xe truoc (front_distance <
        FOLLOW_DISTANCE); neu khong can doi lane thi coi nhu "trong"
        (gia tri nay khong duoc ACCPlanner dung toi trong truong hop do).

        KHOI PHUC 2026-07-02 (xem comment o FOLLOW_DISTANCE phia tren):
        tung thu bo dieu kien nay de "luon kiem tra that", nhung
        SIDE_LANE_MAX_X (13m) khong co can duoi theo x nen kiem tra CA
        PHIA SAU xe - lam lien tuc moi frame trong giao thong mat do vua
        phai gan nhu luon tim thay 1 xe nao do, khien lane_clear gan nhu
        luon False -> lane change KHONG con kich hoat duoc trong bat ky
        hoan canh nao. Khoi phuc dieu kien chan nay: van co the co du
        lieu "chua xac minh" (True mac dinh) khi con xa, nhung do la danh
        doi chap nhan duoc hon la lam gay hoan toan tinh nang doi lane.

        Dung toa do GOC (chua loc theo MAX_ABS_Y) vi vung kiem tra (vd
        -6 < y < -2) nam ngoai pham vi loc cua front-lane (|y| < 4)."""
        if front_distance is None or front_distance >= self.FOLLOW_DISTANCE:
            return True

        mask = (ys > y_min) & (ys < y_max) & (xs < self.SIDE_LANE_MAX_X) & vehicle_mask
        return not np.any(mask)

    def _cluster(self, xs, ys):
        """Clustering don gian: nhom diem theo bin khoang cach x (10 bin
        trong [1,50]). Moi bin co diem -> 1 object, distance/lateral la
        gia tri trung binh (centroid) cua bin do."""
        counts, bin_edges = np.histogram(xs, bins=self.CLUSTER_BINS, range=self.CLUSTER_RANGE)

        objects = []
        last_bin = len(counts) - 1
        for i, count in enumerate(counts):
            if count == 0:
                continue
            low, high = bin_edges[i], bin_edges[i + 1]
            if i == last_bin:
                bin_mask = (xs >= low) & (xs <= high)
            else:
                bin_mask = (xs >= low) & (xs < high)
            objects.append({
                "distance": float(np.mean(xs[bin_mask])),
                "lateral": float(np.mean(ys[bin_mask])),
            })
        return objects

    def get_result(self):
        with self.lock:
            return self.last_result
