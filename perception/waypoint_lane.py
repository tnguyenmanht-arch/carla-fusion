# -*- coding: utf-8 -*-
"""Lay lane state truc tiep tu CARLA waypoint/map API (ground truth cua
simulator), khong qua camera/computer vision."""

import math

import carla


class WaypointLane:
    """Tinh lateral error / heading error / curvature cua xe so voi
    waypoint gan nhat tren lane dang di, dung CARLA map API."""

    def __init__(self, world, vehicle):
        self.world = world
        self.vehicle = vehicle
        self.map = world.get_map()

    def get_lane_state(self):
        """Tra ve dict:
            lateral_error: met, duong = xe lech phai so voi tam lane
            heading_error: radian, duong = xe dang huong phai so voi lane
            curvature: radian/met, tu waypoint lookahead 2m
            waypoint: carla.Waypoint gan xe nhat
            lane_width: met
        """
        vehicle_transform = self.vehicle.get_transform()
        vehicle_location = vehicle_transform.location
        vehicle_yaw = vehicle_transform.rotation.yaw

        wp = self.map.get_waypoint(
            vehicle_location, project_to_road=True,
            lane_type=carla.LaneType.Driving)

        wp_loc = wp.transform.location
        wp_yaw_rad = math.radians(wp.transform.rotation.yaw)
        dx = vehicle_location.x - wp_loc.x
        dy = vehicle_location.y - wp_loc.y
        lateral_error = -dx * math.sin(wp_yaw_rad) + dy * math.cos(wp_yaw_rad)

        heading_error = math.radians(vehicle_yaw - wp.transform.rotation.yaw)
        while heading_error > math.pi:
            heading_error -= 2 * math.pi
        while heading_error < -math.pi:
            heading_error += 2 * math.pi

        next_wps = wp.next(2.0)
        curvature = 0.0
        if next_wps:
            next_wp = next_wps[0]
            next_yaw = math.radians(next_wp.transform.rotation.yaw)
            curvature = (next_yaw - wp_yaw_rad) / 2.0

        return {
            "lateral_error": lateral_error,
            "heading_error": heading_error,
            "curvature": curvature,
            "waypoint": wp,
            "lane_width": wp.lane_width,
        }

    def get_adjacent_lane_waypoint(self, side):
        """Tra ve waypoint cua lane ke ben lane hien tai xe dang o (trai
        neu side<0, phai neu side>0), hoac None neu khong co lane do
        (bien duong / khong phai lane Driving / lane nguoc chieu). Dung
        de lay diem bat dau (anchor) cho mot pha doi lane."""
        wp = self.map.get_waypoint(
            self.vehicle.get_transform().location, project_to_road=True,
            lane_type=carla.LaneType.Driving)
        adjacent = wp.get_left_lane() if side < 0 else wp.get_right_lane()
        if adjacent is None or adjacent.lane_type != carla.LaneType.Driving:
            return None

        # Tren duong 2 chieu khong dai phan cach, get_left_lane() co the
        # tra ve lane NGUOC CHIEU (lane doi dien) - van la Driving nen
        # khong bi loai o tren. Kiem tra huong lane bang forward vector:
        # neu gan nhu doi huong voi lane hien tai (dot < 0) thi day la
        # lane nguoc chieu, KHONG duoc doi sang (se lao vao lane doi
        # dien / xe chay nguoc chieu).
        current_fwd = wp.transform.get_forward_vector()
        adjacent_fwd = adjacent.transform.get_forward_vector()
        dot = current_fwd.x * adjacent_fwd.x + current_fwd.y * adjacent_fwd.y
        if dot < 0:
            return None

        return adjacent

    def get_lane_state_for_waypoint(self, target_wp, distance_traveled):
        """Giong get_lane_state() nhung tinh lateral/heading error so voi
        `target_wp` (mot waypoint cu the, vd tren lane ke ben) thay vi
        waypoint gan xe nhat. `target_wp` duoc day toi truoc
        `distance_traveled` met (bam theo tien do xe di chuyen) truoc khi
        tinh error, tranh dung yen tai 1 diem co dinh trong khi xe da
        chay qua.

        Dung cho lane change: giu tham chieu ON DINH tren 1 lane cu the
        trong suot pha doi lane, thay vi map.get_waypoint(project_to_road)
        moi frame (se nhay sang lane khac ngay khi xe vua bang qua vach
        lane, gay lateral_error nhay dot ngot -> Stanley bu giat manh).

        QUAN TRONG: chi day target_wp toi dung bang distance_traveled
        THUC TE (khong dung san/floor lon nhu 0.1m) - xe hau nhu luon
        cham luc bat dau doi lane (chi kich hoat tu FOLLOW-braking), neu
        ep target_wp tien nhanh hon xe that, no se bo xa vi tri xe. Tren
        duong thang khong sao, nhung o khuc cua/gan giao lo, target_wp bi
        day qua xa se mang sai huong (yaw) so voi doan duong xe dang o,
        khien lateral_error tinh sai (co the bao "gan xong" du xe chua he
        doi lane) - day chinh la nguyen nhan gay bug "hien CHANGE_LANE
        nhung bi keo nguoc ve lane cu". Epsilon 0.001 chi de tranh goi
        .next(0.0).
        """
        if distance_traveled > 0.001:
            next_wps = target_wp.next(distance_traveled)
            if next_wps:
                target_wp = next_wps[0]

        vehicle_transform = self.vehicle.get_transform()
        vehicle_location = vehicle_transform.location
        vehicle_yaw = vehicle_transform.rotation.yaw

        wp_loc = target_wp.transform.location
        wp_yaw_rad = math.radians(target_wp.transform.rotation.yaw)
        dx = vehicle_location.x - wp_loc.x
        dy = vehicle_location.y - wp_loc.y
        lateral_error = -dx * math.sin(wp_yaw_rad) + dy * math.cos(wp_yaw_rad)

        heading_error = math.radians(vehicle_yaw - target_wp.transform.rotation.yaw)
        while heading_error > math.pi:
            heading_error -= 2 * math.pi
        while heading_error < -math.pi:
            heading_error += 2 * math.pi

        lane_state = {
            "lateral_error": lateral_error,
            "heading_error": heading_error,
            "waypoint": target_wp,
        }
        return lane_state, target_wp

    def get_debug_waypoints(self, num=20, spacing=2.0):
        """Tra ve list carla.Location cua `num` waypoint phia truoc xe,
        cach nhau `spacing` met (dung wp.next() lap lai), de ve overlay
        len camera/HUD va lam hanh lang lane cho LidarCluster
        (_compute_lane_corridor_mask).

        O giao lo/nga re, wp.next() co the tra ve NHIEU waypoint kha di
        (cac lane/huong khac nhau tai diem re). Neu cu lay [0] mot cach
        mu quang, ket qua se khong on dinh giua cac lan goi (moi frame co
        the "nhay" sang mot nhanh khac) - da xac nhan qua debug log gay
        hanh lang phia truoc chap chon, lam AEB/FOLLOW giat luc re trai o
        giao lo. Khi co nhieu lua chon, uu tien waypoint co huong (yaw)
        GAN NHAT voi waypoint hien tai (di "thang" theo duong dang di,
        kha nang cao la lane goc dang bam thay vi nhay sang lane cat
        ngang/re khac) - giu hanh lang ON DINH qua tung frame."""
        vehicle_location = self.vehicle.get_transform().location
        wp = self.map.get_waypoint(
            vehicle_location, project_to_road=True,
            lane_type=carla.LaneType.Driving)

        locations = []
        current = wp
        for _ in range(num):
            next_wps = current.next(spacing)
            if not next_wps:
                break
            if len(next_wps) == 1:
                current = next_wps[0]
            else:
                current_yaw = current.transform.rotation.yaw
                current = min(
                    next_wps,
                    key=lambda w: abs(self._yaw_diff(w.transform.rotation.yaw, current_yaw)))
            locations.append(current.transform.location)
        return locations

    @staticmethod
    def _yaw_diff(a, b):
        """Chenh lech goc (do) tu b sang a, quy ve [-180, 180]."""
        d = (a - b) % 360.0
        if d > 180.0:
            d -= 360.0
        return d
