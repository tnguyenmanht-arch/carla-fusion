# -*- coding: utf-8 -*-
"""Quan ly mode lai xe: AUTO (ACCPlanner cho throttle/brake + Stanley
lane keeping, co lane-change tu dong va dung den do/vang) va MANUAL_LKA
(lai bang tay, Stanley ho tro lane keeping, co the override tam thoi
bang keyboard steer). lane_state lay tu WaypointLane (ground truth CARLA
map), khong can world/map o day nua.

Trong AUTO mode co them 1 state machine con (drive_state) rieng cho viec
doi lane: NORMAL (ACC + lane-keeping binh thuong) / LANE_CHANGE (tat han
throttle/brake cua ACC, dung bo dieu khien rieng + lai bam 100% theo lane
dich). Truoc day ACC va thao tac doi lane chay CHUNG, canh tranh nhau moi
frame - la nguon goc nhieu bug (ACC lien tuc "de xuat" doi lane du dang
o cooldown, xe bi keo nguoc ve lane cu giua chung pha doi lane...). Tach
han 2 state loai bo hoan toan lop bug do."""

import carla
import pygame


class ModeManager:
    """State machine 2 mode (AUTO / MANUAL_LKA), toggle bang phim M."""

    MODE_AUTO = "AUTO"
    MODE_MANUAL_LKA = "MANUAL_LKA"
    MODE_RED_LIGHT = "RED LIGHT"

    KEYBOARD_STEER = 0.5
    OVERRIDE_STEER_THRESHOLD = 0.0
    OVERRIDE_TIMEOUT_S = 1.5

    # --- Drive state (chi co y nghia trong AUTO mode) ---
    DRIVE_STATE_NORMAL = "NORMAL"
    DRIVE_STATE_LANE_CHANGE = "LANE_CHANGE"

    # Truoc day chi commit doi lane khi front_distance <= 10m - qua hep:
    # voi NPC phia truoc dang DI CHUYEN (khong dung yen), brake cua FOLLOW
    # thuong tu on dinh khoang cach bam theo o dau do TREN 10m (vd 11-14m)
    # roi cu bam mai o do, khong bao gio thuc su lot xuong duoi 10m de
    # duoc xet doi lane - du lane ben canh dang trong. Ket qua: change
    # lane gan nhu khong bao gio xay ra voi xe phia truoc dang chay cham
    # (chi hoat dong voi vat can dung yen, vd den do/xe do, vi luc do
    # khoang cach chac chan tiep tuc giam).
    #
    # Fix: bo han dieu kien khoang cach - hex dang FOLLOW (da bat dau
    # phan ung voi xe phia truoc) va lane trong la commit NGAY, khong doi
    # them. Cang commit som (con nhieu khoang trong) cang AN TOAN hon,
    # khong phai rui ro hon - viec gioi han "lane co du an toan de doi
    # khong" da nam o SIDE_LANE_MAX_X (LidarCluster, hien 10m: xe trong
    # 10m o lane dich moi bi coi la "khong trong").
    LANE_CHANGE_TARGET_SPEED_MS = 20.0 / 3.6  # ~20km/h, than trong hon TARGET_SPEED_MS binh thuong
    LANE_CHANGE_COMPLETE_LATERAL_M = 0.3      # duoi muc nay coi nhu da vao gan tam lane dich
    LANE_CHANGE_MIN_DURATION_S = 1.0          # toi thieu chay bao lau truoc khi duoc coi la xong
    # 6.0 -> 8.0: them luoi an toan phu, xem LANE_CHANGE_THROTTLE_CAP.
    LANE_CHANGE_MAX_DURATION_S = 8.0          # qua lau van chua xong -> huy, ve NORMAL (an toan)
    LANE_CHANGE_COOLDOWN_S = 2.0              # sau khi xong/huy, khong cho commit pha moi ngay

    # Xe thuong commit doi lane dung luc gan dung yen (0-2km/h) - vi
    # truoc do dang FOLLOW/AEB phanh gan het toc do. O toc do rat thap,
    # DU danh het lai (MAX_STEER) van khong tao ra du dich chuyen NGANG
    # (giong xe that: dung yen quay het vo-lang cung khong "let" sang
    # lane duoc, phai lan banh thi lai moi co tac dung). Truoc day ga
    # trong luc doi lane bi tran o 0.5 (kha "hien"), qua yeu de tang toc
    # nhanh tu gan 0 -> mat 6s van chua du toc do de lai co tac dung,
    # timeout ma van con cach xa tam lane dich. Tang tran + he so de tang
    # toc QUYET DOAN hon luc con cham, van giam dan khi gan toi
    # LANE_CHANGE_TARGET_SPEED_MS (cung cong thuc dang, chi tang do "dam"
    # ban dau).
    LANE_CHANGE_THROTTLE_CAP = 0.8
    LANE_CHANGE_THROTTLE_GAIN_MULT = 1.5

    # --- Doi lane SOM/CHU DONG (THEM MOI 2026-07-02, khong dung toi/sua
    # logic FOLLOW-commit o tren - hoan toan tach biet de khong anh huong
    # hanh vi da on dinh). Truoc day chi xet doi lane khi DA vao FOLLOW
    # (da bat dau phanh) - voi xe phia truoc con xa nhung ro rang cham
    # hon han va lane ben da trong san, cach nay cu doi tu tu phanh gan
    # lai roi moi doi lane, kem tu nhien hon tai xe that (thay duong
    # trong la tap qua ngay, khong doi toi gan). Nhanh nay chi hoat dong
    # khi dang CRUISE (chua phanh gi ca) va dang tien gan mot vat can o
    # xa (closing_speed du lon, loc nhieu) - dung bien theo doi
    # closing_speed RIENG (_early_prev_front_distance), KHONG dung
    # ACCPlanner, de dam bao 0% dung cham vao acc_planner.py da duoc xac
    # nhan on dinh.
    EARLY_LANE_CHANGE_MIN_CLOSING_SPEED = 1.0  # m/s, loc nhieu/toc do gan bang nhau

    # Fix "false FOLLOW": ACC bao FOLLOW nhung xe dang dung yen va vat
    # can khong thuc su gan -> nhieu kha nang la state cu con sot lai tu
    # frame truoc, ep ve CRUISE de xe khong bi ket vinh vien.
    STALL_SPEED_THRESHOLD_MS = 0.1
    STALL_FRONT_DISTANCE_THRESHOLD_M = 8.0
    STALL_RECOVERY_THROTTLE = 0.5

    # Minimum throttle de xe khong dung yen vinh vien trong AUTO mode
    # (tru truong hop AEB hoac dang chu dong phanh - brake > 0).
    MIN_AUTO_THROTTLE = 0.1

    # Rate limit throttle/brake trong AUTO mode (don vi/giay) de tao cam
    # giac tang/giam toc dan thay vi nhay step ngay lap tuc trong 1 frame.
    # AEB (emergency) BYPASS rate limit nay - phanh khan cap phai tuc thi.
    MAX_BRAKE_RATE = 2.5     # brake 0->1 mat ~0.4s
    MAX_THROTTLE_RATE = 2.0  # throttle 0->1 mat 0.5s

    def __init__(self, vehicle, stanley_controller, acc_planner, waypoint_lane):
        self.vehicle = vehicle
        self.stanley = stanley_controller
        self.acc = acc_planner
        self.waypoint_lane = waypoint_lane

        self.current_mode = self.MODE_MANUAL_LKA
        self.override_timer = 0.0

        self.drive_state = self.DRIVE_STATE_NORMAL
        self._lane_change_target_wp = None
        self._lane_change_direction = None
        self._lane_change_elapsed = 0.0
        self._lane_change_cooldown = 0.0

        # --- Doi lane SOM/CHU DONG (THEM MOI 2026-07-02) - bien rieng,
        # KHONG chia se voi acc_planner._prev_front_distance.
        self._early_prev_front_distance = None

        # --- DEBUG TAM THOI (xoa sau khi tim ra cho ket) ---
        self._debug_last_acc_mode = None
        self._debug_lane_change_log_timer = 0.0
        self._debug_follow_log_timer = 0.0

        self._last_auto_throttle = 0.0
        self._last_auto_brake = 0.0

        # Cap nhat moi lan update(), de main.py doc lai cho HUD ma khong
        # can goi acc_planner.compute() rieng (se khong thay duoc cac
        # fix ghi de o day: false FOLLOW, den do, lane change...).
        self.last_acc_mode = self.MODE_AUTO
        self.last_front_distance = None

    @staticmethod
    def _rate_limit(target, last, max_rate, dt):
        """Gioi han buoc thay doi cua `target` so voi `last` toi da
        max_rate*dt moi frame (giong cach clamp steering trong CARLA
        VehiclePIDController.run_step(), ap dung cho throttle/brake)."""
        max_delta = max_rate * dt
        if target > last + max_delta:
            return last + max_delta
        if target < last - max_delta:
            return last - max_delta
        return target

    @property
    def current_mode_name(self):
        if self.current_mode == self.MODE_AUTO:
            return "AUTO"
        return "MANUAL+LKA"

    def toggle_mode(self):
        self.current_mode = (
            self.MODE_MANUAL_LKA if self.current_mode == self.MODE_AUTO
            else self.MODE_AUTO)

        if self.current_mode == self.MODE_AUTO:
            # Xoa sach state cu (override/lane-change) tu truoc khi chuyen
            # mode, tranh ap dung offset/override "ma" ngay khi vao AUTO.
            self.drive_state = self.DRIVE_STATE_NORMAL
            self._lane_change_target_wp = None
            self._lane_change_direction = None
            self._lane_change_elapsed = 0.0
            self._lane_change_cooldown = 0.0
            self._early_prev_front_distance = None
            self.override_timer = 0.0

    def update(self, keys, lane_state, dt, front_distance, left_lane_clear,
               right_lane_clear, tl_state="GREEN", narrow_gap_clearance=None):
        """keys: ket qua cua pygame.key.get_pressed(). lane_state: dict tu
        WaypointLane.get_lane_state(). dt: thoi gian (giay) tu frame
        truoc. front_distance/left_lane_clear/right_lane_clear/
        narrow_gap_clearance: tu LidarCluster.get_result(). tl_state:
        "RED"/"YELLOW"/"GREEN" tu get_traffic_light_state().

        Tra ve carla.VehicleControl.
        """
        speed = self.vehicle.get_velocity().length()
        heading_error = lane_state["heading_error"]
        lateral_error = lane_state["lateral_error"]

        steering = self.stanley.compute(heading_error, lateral_error, speed)

        # ACC luon duoc tinh moi frame (ca 2 drive_state, ca luc dang
        # MANUAL_LKA) de: (1) last_acc_mode/HUD luon co san, (2) closing-
        # speed bookkeeping ben trong ACCPlanner khong bi gian doan khi
        # doi state, (3) AEB luon duoc kiem tra ke ca dang LANE_CHANGE
        # (xem nhanh LANE_CHANGE ben duoi - AEB khong bao gio bi tat).
        acc_result = self.acc.compute(speed, front_distance, dt, narrow_gap_clearance)

        if self._lane_change_cooldown > 0:
            self._lane_change_cooldown -= dt

        if self.drive_state == self.DRIVE_STATE_NORMAL:
            throttle = acc_result["throttle"]
            brake = acc_result["brake"]
            mode = acc_result["mode"]

            if mode == self.acc.MODE_FOLLOW and speed < self.STALL_SPEED_THRESHOLD_MS:
                if front_distance is not None and front_distance > self.STALL_FRONT_DISTANCE_THRESHOLD_M:
                    # FOLLOW nhung xe dung yen va vat can khong thuc su
                    # gan -> nhieu kha nang la state cu con sot, ep ve
                    # CRUISE.
                    throttle = self.STALL_RECOVERY_THROTTLE
                    brake = 0.0
                    mode = self.acc.MODE_CRUISE

            auto_steer = steering

            # LidarCluster chi biet "khong co vat can" trong bang do,
            # KHONG biet lane do co THUC SU TON TAI va CUNG CHIEU hay
            # khong (vd lane trai tren duong 2 chieu la lane doi dien).
            # Gate lai bang WaypointLane truoc khi quyet dinh.
            gated_left_clear = left_lane_clear and self.waypoint_lane.get_adjacent_lane_waypoint(-1) is not None
            gated_right_clear = right_lane_clear and self.waypoint_lane.get_adjacent_lane_waypoint(1) is not None

            # --- DEBUG TAM THOI: log moi lan ACC doi mode, kem ca trang
            # thai lane 2 ben va cooldown, de xem xe co dang o FOLLOW du
            # lau khong / co lane trong khong / co dang bi cooldown chan
            # khong doc lai. Xoa sau khi tim ra cho ket. ---
            if acc_result["mode"] != self._debug_last_acc_mode:
                print("[DEBUG] ACC %s->%s | front=%s left_clear=%s right_clear=%s "
                      "cooldown=%.1f speed=%.1fkm/h" % (
                          self._debug_last_acc_mode, acc_result["mode"],
                          ("%.1fm" % front_distance) if front_distance is not None else "None",
                          gated_left_clear, gated_right_clear,
                          self._lane_change_cooldown, speed * 3.6))
                self._debug_last_acc_mode = acc_result["mode"]

            # --- DEBUG TAM THOI: log DINH KY (khong chi luc doi mode) khi
            # dang FOLLOW - de xem left_clear/right_clear co thuc su duoc
            # cap nhat/thay doi trong SUOT thoi gian FOLLOW hay khong (vd
            # xe cu o FOLLOW nhieu giay tu 15m xuong 5m, muon biet lane co
            # bao gio "mo ra" giua chung khong, khong chi ngay luc vua vao
            # FOLLOW). Xoa sau khi tim ra cho ket. ---
            if acc_result["mode"] == self.acc.MODE_FOLLOW:
                self._debug_follow_log_timer += dt
                if self._debug_follow_log_timer >= 0.3:
                    self._debug_follow_log_timer = 0.0
                    print("[DEBUG] FOLLOW watch: front=%s left_clear=%s right_clear=%s "
                          "cooldown=%.1f speed=%.1fkm/h" % (
                              ("%.1fm" % front_distance) if front_distance is not None else "None",
                              gated_left_clear, gated_right_clear,
                              self._lane_change_cooldown, speed * 3.6))
            else:
                self._debug_follow_log_timer = 0.0

            # Xem co nen COMMIT sang LANE_CHANGE khong: dang FOLLOW that su
            # (co vat can trong hanh lang duong di - da bat dau phan ung)
            # VA co lane trong, va khong dang cooldown sau 1 lan doi lane
            # truoc do. KHONG doi toi mot khoang cach cu the nao nua -
            # xem giai thich o LANE_CHANGE_TARGET_SPEED_MS phia tren.
            if (acc_result["mode"] == self.acc.MODE_FOLLOW
                    and self._lane_change_cooldown <= 0):
                side, direction = None, None
                if gated_left_clear:
                    side, direction = -1, "LEFT"
                elif gated_right_clear:
                    side, direction = 1, "RIGHT"

                if side is not None:
                    target_wp = self.waypoint_lane.get_adjacent_lane_waypoint(side)
                    if target_wp is not None:
                        # --- DEBUG TAM THOI ---
                        print("[DEBUG] COMMIT lane change dir=%s front=%.1fm speed=%.1fkm/h" % (
                            direction, front_distance, speed * 3.6))
                        self.drive_state = self.DRIVE_STATE_LANE_CHANGE
                        self._lane_change_target_wp = target_wp
                        self._lane_change_direction = direction
                        self._lane_change_elapsed = 0.0
                        self._debug_lane_change_log_timer = 0.0

            # --- THEM MOI 2026-07-02: doi lane SOM/CHU DONG. Chi xet khi
            # van dang CRUISE that su (khong dung acc_result["mode"] tu
            # nhanh FOLLOW-commit o tren - nhanh do da chay xong, khong
            # can lam lai) va CHUA commit o tren. Tu theo doi closing
            # speed RIENG, khong dung chung bien voi ACCPlanner, de dam
            # bao khong dung cham logic FOLLOW/CRUISE/AEB da on dinh. ---
            if self.drive_state == self.DRIVE_STATE_NORMAL:
                early_closing_speed = 0.0
                if (front_distance is not None and self._early_prev_front_distance is not None
                        and dt > 0.0):
                    early_closing_speed = (self._early_prev_front_distance - front_distance) / dt
                self._early_prev_front_distance = front_distance

                if (acc_result["mode"] == self.acc.MODE_CRUISE
                        and front_distance is not None
                        and early_closing_speed >= self.EARLY_LANE_CHANGE_MIN_CLOSING_SPEED
                        and self._lane_change_cooldown <= 0):
                    # Dang CRUISE (chua can phanh gi) nhung dang tien gan
                    # 1 vat can cham hon o phia truoc, con ngoai
                    # FOLLOW_DISTANCE - neu lane ben da trong san thi
                    # doi SOM luon, khong doi den luc phai phanh (FOLLOW)
                    # moi xet, giong tai xe tu tin thay duong trong la
                    # tap qua ngay.
                    side, direction = None, None
                    if gated_left_clear:
                        side, direction = -1, "LEFT"
                    elif gated_right_clear:
                        side, direction = 1, "RIGHT"

                    if side is not None:
                        target_wp = self.waypoint_lane.get_adjacent_lane_waypoint(side)
                        if target_wp is not None:
                            # --- DEBUG TAM THOI ---
                            print("[DEBUG] EARLY COMMIT lane change dir=%s front=%.1fm "
                                  "closing=%.1fm/s speed=%.1fkm/h" % (
                                      direction, front_distance, early_closing_speed, speed * 3.6))
                            self.drive_state = self.DRIVE_STATE_LANE_CHANGE
                            self._lane_change_target_wp = target_wp
                            self._lane_change_direction = direction
                            self._lane_change_elapsed = 0.0
                            self._debug_lane_change_log_timer = 0.0

        else:  # DRIVE_STATE_LANE_CHANGE
            self._lane_change_elapsed += dt
            lane_change_state, self._lane_change_target_wp = self.waypoint_lane.get_lane_state_for_waypoint(
                self._lane_change_target_wp, speed * dt)
            auto_steer = self.stanley.compute(
                lane_change_state["heading_error"], lane_change_state["lateral_error"], speed)

            # Toc do rieng cho pha doi lane - HOAN TOAN khong dung
            # throttle/brake cua ACC (tru AEB, xem duoi). Day chinh la
            # "tat cruise/follow tam thoi" trong luc doi lane. Ga QUYET
            # DOAN hon khi con cach xa toc do muc tieu (xem
            # LANE_CHANGE_THROTTLE_CAP) - can du toc do de lai co tac
            # dung dich chuyen ngang, dac biet khi vua commit tu gan
            # dung yen (sau FOLLOW/AEB).
            speed_error = self.LANE_CHANGE_TARGET_SPEED_MS - speed
            throttle = max(0.0, min(
                self.LANE_CHANGE_THROTTLE_CAP,
                0.4 + self.acc.KP_SPEED * self.LANE_CHANGE_THROTTLE_GAIN_MULT * speed_error))
            brake = 0.0
            mode = self.DRIVE_STATE_LANE_CHANGE

            # --- DEBUG TAM THOI: log tien do moi ~0.5s trong luc doi lane
            # - xem lateral_error co giam dan khong hay dung im. Xoa sau
            # khi tim ra cho ket. ---
            self._debug_lane_change_log_timer += dt
            if self._debug_lane_change_log_timer >= 0.5:
                self._debug_lane_change_log_timer = 0.0
                print("[DEBUG] LANE_CHANGE progress: elapsed=%.1fs lateral_error=%.2fm "
                      "speed=%.1fkm/h front=%s" % (
                          self._lane_change_elapsed, lane_change_state["lateral_error"],
                          speed * 3.6,
                          ("%.1fm" % front_distance) if front_distance is not None else "None"))

            # Xac nhan doi lane xong: dua tren waypoint (lateral_error
            # nho, da chay du lau de tranh false-complete tuc thi) VA
            # perception hien tai (front_distance - da qua fusion camera
            # YOLO + LiDAR - khong bao hieu nguy hiem o vi tri moi).
            completed = (
                self._lane_change_elapsed >= self.LANE_CHANGE_MIN_DURATION_S
                and abs(lane_change_state["lateral_error"]) < self.LANE_CHANGE_COMPLETE_LATERAL_M
                and (front_distance is None or front_distance > self.acc.MIN_DISTANCE))
            timed_out = self._lane_change_elapsed >= self.LANE_CHANGE_MAX_DURATION_S

            if completed or timed_out:
                # --- DEBUG TAM THOI ---
                print("[DEBUG] EXIT lane change: %s | elapsed=%.1fs lateral_error=%.2fm" % (
                    "COMPLETED" if completed else "TIMED_OUT",
                    self._lane_change_elapsed, lane_change_state["lateral_error"]))
                self.drive_state = self.DRIVE_STATE_NORMAL
                self._lane_change_target_wp = None
                self._lane_change_direction = None
                self._lane_change_cooldown = self.LANE_CHANGE_COOLDOWN_S

            # AN TOAN TUYET DOI: du dang trong pha doi lane, AEB (vat that
            # su rat gan trong hanh lang duong di) van phai duoc ton
            # trong ngay lap tuc - KHONG bao gio bi "tat" boi drive_state
            # LANE_CHANGE.
            if acc_result["mode"] == self.acc.MODE_AEB:
                throttle = 0.0
                brake = 1.0
                mode = self.acc.MODE_AEB

        if tl_state in ("RED", "YELLOW"):
            # Den do/vang uu tien cao nhat, ghi de toan bo ket qua truoc do.
            throttle = 0.0
            brake = 0.7
            mode = self.MODE_RED_LIGHT

        if throttle < self.MIN_AUTO_THROTTLE and brake == 0.0 and mode != self.acc.MODE_AEB:
            throttle = self.MIN_AUTO_THROTTLE

        self.last_acc_mode = mode
        self.last_front_distance = front_distance

        if mode == self.acc.MODE_AEB:
            # Emergency brake phai tuc thi, khong duoc rate-limit.
            self._last_auto_throttle = throttle
            self._last_auto_brake = brake
        else:
            throttle = self._rate_limit(throttle, self._last_auto_throttle, self.MAX_THROTTLE_RATE, dt)
            brake = self._rate_limit(brake, self._last_auto_brake, self.MAX_BRAKE_RATE, dt)
            self._last_auto_throttle = throttle
            self._last_auto_brake = brake

        if self.current_mode == self.MODE_AUTO:
            return carla.VehicleControl(
                throttle=throttle, brake=brake,
                steer=auto_steer, hand_brake=False)

        # MODE_MANUAL_LKA
        manual_throttle = 0.7 if keys[pygame.K_w] else 0.0
        manual_brake = 0.7 if keys[pygame.K_s] else 0.0
        hand_brake = bool(keys[pygame.K_SPACE])

        key_steer = -self.KEYBOARD_STEER if keys[pygame.K_a] else (
            self.KEYBOARD_STEER if keys[pygame.K_d] else 0.0)
        if abs(key_steer) > self.OVERRIDE_STEER_THRESHOLD:
            self.override_timer = self.OVERRIDE_TIMEOUT_S

        # Trong luc override_timer > 0 (ke ca vua nha A/D), uu tien
        # key_steer (co the la 0.0 ngay sau khi nha phim) thay vi Stanley,
        # de tranh giat lai dot ngot ve LKA ngay khi tha tay lai.
        if self.override_timer > 0:
            self.override_timer -= dt
            final_steer = key_steer
        else:
            final_steer = steering

        return carla.VehicleControl(
            throttle=manual_throttle, brake=manual_brake,
            steer=final_steer, hand_brake=hand_brake)
