# -*- coding: utf-8 -*-
"""ACCPlanner: Adaptive Cruise Control don gian - bam target speed khi
duong trong, giam toc dan/bam theo xe truoc, AEB khi qua gan.

CHI lo throttle/brake dua tren khoang cach/toc do - KHONG biet gi ve
lane-change (ModeManager so huu toan bo quyet dinh/thuc hien/xac nhan
doi lane, xem control/mode_manager.py). Truoc day ACCPlanner tung "de
xuat" doi lane roi ModeManager co the khong lam theo (vd dang cooldown)
- gay bug ACC tu y tang toc du chua thuc su doi duoc lane. Tach rieng
hoan toan de tranh lop bug do."""


class ACCPlanner:
    """Tinh throttle/brake dua tren front_distance (tu LidarCluster)."""

    TARGET_SPEED_MS = 30.0 / 3.6  # 30 km/h
    # Tung thu 40m (giam toc rat som) nhung bi che la phan ung qua som/
    # thua - xe moi thay vat 40m da vao FOLLOW. Ha xuong 15m: gan sat
    # LANE_CHANGE_COMMIT_DISTANCE (10m, xem ModeManager) de xe cu CRUISE
    # binh thuong toi gan, chi con 1 khoang dem ~5m truoc diem commit doi
    # lane - du de phanh em hon neu chang may khong doi lane duoc (khong
    # phai phanh gap tu ngay diem commit). KP_FOLLOW tinh lai theo ty le
    # 0.6/FOLLOW_DISTANCE (giong logic cu, brake ~cham MAX_FOLLOW_BRAKE
    # dung luc gan nguong AEB).
    FOLLOW_DISTANCE = 15.0        # met
    MIN_DISTANCE = 5.0            # met, AEB threshold (last-resort, khong lam muot)
    KP_SPEED = 0.05
    KP_FOLLOW = 0.04              # = 0.6/15, giu nguyen "hinh dang" duong cong phanh
    KP_CLOSING_SPEED = 0.15       # cong them brake theo toc do tien lai gan (m/s)
    MAX_FOLLOW_BRAKE = 0.6        # gioi han duoi AEB (1.0) de FOLLOW luon "nhe" hon AEB

    # Hysteresis cho ranh gioi CRUISE<->FOLLOW: neu xe truoc di gan bang
    # toc do minh, front_distance co the dao dong sat ngay FOLLOW_DISTANCE
    # (vd 14.9m/15.1m xen ke moi frame), khien mode nhay CRUISE/FOLLOW
    # lien tuc -> xe giat cuc, toc do khong on dinh. Khi DA dang o FOLLOW,
    # phai vuot qua FOLLOW_DISTANCE + FOLLOW_EXIT_MARGIN moi duoc thoat ve
    # CRUISE (nguong vao va nguong ra khac nhau).
    FOLLOW_EXIT_MARGIN = 3.0      # met

    # CAUTION: vat o "mep" duong di (dai phan cach/NPC sat lane hep) khong
    # chan thang duong nhung khe ho con lai (narrow_gap_clearance, tu
    # LidarCluster) qua hep -> giam toc xuong CAUTION_SPEED_MS de di qua
    # can than thay vi giu nguyen CRUISE hoac dung han. Chi ap dung khi
    # mode se la CRUISE (khong co gi chan thang duong ca) - KHONG bao gio
    # ghi de AEB/FOLLOW.
    CAUTION_CLEARANCE_THRESHOLD = 0.5  # met, duoi muc nay moi coi la "hep"
    CAUTION_SPEED_MS = 10.0 / 3.6      # ~10 km/h

    MODE_CRUISE = "CRUISE"
    MODE_AEB = "AEB"
    MODE_FOLLOW = "FOLLOW"
    MODE_CAUTION = "CAUTION"

    def __init__(self):
        self._prev_front_distance = None
        self._in_follow_zone = False  # state cho hysteresis CRUISE<->FOLLOW

    def compute(self, current_speed_ms, front_distance, dt, narrow_gap_clearance=None):
        """current_speed_ms: van toc xe hien tai (m/s). front_distance:
        khoang cach (met) toi vat can gan nhat TRONG hanh lang duong di
        (tu LidarCluster), hoac None neu khong co. dt: thoi gian (giay)
        tu frame truoc, dung de uoc luong closing speed tu do bien thien
        cua front_distance. narrow_gap_clearance: khoang ho con lai (met,
        tu LidarCluster) toi vat o MEP duong di (khong chan thang) - None
        neu khong co vat nao o mep.

        Tra ve dict: throttle, brake, mode, front_distance.
        """
        closing_speed = 0.0
        if (front_distance is not None and self._prev_front_distance is not None
                and dt > 0.0):
            # Duong = dang tien lai gan (khoang cach giam dan giua 2 frame).
            closing_speed = (self._prev_front_distance - front_distance) / dt
        self._prev_front_distance = front_distance

        if front_distance is None:
            # Khong co xe truoc, bam target speed.
            speed_error = self.TARGET_SPEED_MS - current_speed_ms
            throttle = max(0.0, min(1.0, 0.4 + self.KP_SPEED * speed_error))
            brake = 0.0
            mode = self.MODE_CRUISE
            self._in_follow_zone = False

        elif front_distance < self.MIN_DISTANCE:
            # AEB - emergency brake. Day la "last-resort", phai tuc thi,
            # khong duoc lam muot/ramp (giong that: phanh khan cap khong
            # duoc phep cham tre). KHONG duoc tat trong bat ky truong hop
            # nao, ke ca dang trong pha doi lane (xem ModeManager).
            throttle = 0.0
            brake = 1.0
            mode = self.MODE_AEB
            self._in_follow_zone = False

        else:
            # Hysteresis: neu DANG o FOLLOW, phai vuot qua FOLLOW_DISTANCE
            # + FOLLOW_EXIT_MARGIN moi duoc thoat ve CRUISE; neu CHUA o
            # FOLLOW, van vao FOLLOW ngay khi duoi FOLLOW_DISTANCE nhu cu.
            # Tranh mode nhay CRUISE/FOLLOW lien tuc khi xe truoc di gan
            # bang toc do minh (front_distance dao dong sat bien).
            follow_boundary = (
                self.FOLLOW_DISTANCE + self.FOLLOW_EXIT_MARGIN if self._in_follow_zone
                else self.FOLLOW_DISTANCE)

            if front_distance < follow_boundary:
                # Follow mode - brake tang dan theo ca khoang cach thieu
                # hut LAN toc do tien lai gan (TTC-aware), thay vi chi
                # phu thuoc khoang cach. Gioi han duoi MAX_FOLLOW_BRAKE de
                # luon "nhe" hon AEB. follow_gap co the am (khi dang o
                # vung dem hysteresis, front_distance > FOLLOW_DISTANCE)
                # - brake se tu nhien ve 0 qua max(0.0, ...) ben duoi.
                follow_gap = self.FOLLOW_DISTANCE - front_distance
                brake = max(0.0, min(
                    self.MAX_FOLLOW_BRAKE,
                    self.KP_FOLLOW * follow_gap + self.KP_CLOSING_SPEED * max(0.0, closing_speed)))
                throttle = 0.0
                mode = self.MODE_FOLLOW
                self._in_follow_zone = True
            else:
                # Xe truoc con xa, bam target speed.
                speed_error = self.TARGET_SPEED_MS - current_speed_ms
                throttle = max(0.0, min(1.0, 0.4 + self.KP_SPEED * speed_error))
                brake = 0.0
                mode = self.MODE_CRUISE
                self._in_follow_zone = False

        # CAUTION - chi ghi de khi KHONG co gi chan thang duong di (mode
        # van la CRUISE) nhung co vat o mep lane voi khe ho hep
        # (narrow_gap_clearance). KHONG bao gio cham vao AEB/FOLLOW -
        # nhung nhanh do da xu ly dung truong hop co vat THUC SU chan
        # duong roi.
        if (mode == self.MODE_CRUISE and narrow_gap_clearance is not None
                and narrow_gap_clearance < self.CAUTION_CLEARANCE_THRESHOLD):
            speed_error = self.CAUTION_SPEED_MS - current_speed_ms
            if speed_error < 0.0:
                # Dang chay nhanh hon toc do "bo qua" - phanh nhe de giam
                # xuong, khong dung han.
                throttle = 0.0
                brake = max(0.0, min(0.4, -self.KP_SPEED * speed_error))
            else:
                throttle = max(0.0, min(0.3, 0.2 + self.KP_SPEED * speed_error))
                brake = 0.0
            mode = self.MODE_CAUTION

        return {
            "throttle": throttle,
            "brake": brake,
            "mode": mode,
            "front_distance": front_distance,
        }
