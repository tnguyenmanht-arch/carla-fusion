# -*- coding: utf-8 -*-
"""Stanley controller cho lane keeping, dung lateral_error/heading_error
tu WaypointLane (ground truth CARLA map, don vi met/radian thuc)."""

import math


class StanleyController:
    """Tinh steering tu heading error (rad) va cross track error (met)
    theo cong thuc Stanley chuan."""

    K = 0.8          # cross track gain
    KS = 2.0         # softening constant, tranh chia 0 khi speed ~ 0
    MAX_STEER = 0.6  # gioi han output [-0.6, 0.6]

    def compute(self, heading_error_rad, lateral_error_m, speed_mps):
        """heading_error_rad: radian, duong = xe huong phai so voi lane.
        lateral_error_m: met, duong = xe lech phai so voi tam lane.
        speed_mps: van toc xe hien tai (m/s).

        Tra ve steering trong [-1.0, 1.0] (thuc te bi gioi han chat hon
        boi MAX_STEER, tuc [-0.6, 0.6]).
        """
        cte_term = math.atan2(self.K * lateral_error_m, speed_mps + self.KS)
        # CARLA: steer am = trai, duong = phai. lateral_error/heading_error
        # duong nghia la xe dang lech/huong PHAI, nen can steer AM de quay
        # ve trai (ve tam lane) -> dao dau toan bo expression.
        steering = -(heading_error_rad + cte_term)

        return max(-self.MAX_STEER, min(self.MAX_STEER, steering))
