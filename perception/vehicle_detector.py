# -*- coding: utf-8 -*-
"""VehicleDetector: chay YOLOv8-nano (ultralytics) tren anh RGB camera de
lay bounding box cac vat the giao thong (nguoi/xe dap/o to/xe may/bus/xe
tai). Dung de loc bo vat the TINH (via he, dai phan cach, hang rao cay)
khoi LiDAR trong LidarCluster - chung khong co bounding box YOLO nen se
bi loai khoi front-obstacle/side-lane-clear.

Chay tren 1 thread rieng (daemon), khong block main pygame loop hay
LiDAR sensor callback thread - giong pattern LidarCluster (threading.Lock
+ get_result())."""

import threading

# COCO class id: person, bicycle, car, motorcycle, bus, truck (giong
# ~/carla/my_fusion/fusion.py - da kiem chung tren cung stack CARLA nay).
TRAFFIC_CLASS_IDS = [0, 1, 2, 3, 5, 7]
CONFIDENCE_THRESHOLD = 0.35


class VehicleDetector:
    """Nhan 1 frame RGB moi qua submit_frame() (khong block), chay YOLO
    o thread rieng, cache bounding box moi nhat qua get_last_boxes()."""

    def __init__(self, weights_path):
        from ultralytics import YOLO  # import cham, chi can khi thuc su dung
        self.model = YOLO(weights_path)

        self._frame_lock = threading.Lock()
        self._latest_frame = None

        self._result_lock = threading.Lock()
        self._last_boxes = None  # None = chua chay lan nao (warm-up)

        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def submit_frame(self, rgb_array):
        """Luu frame RGB (H,W,3) moi nhat de worker thread xu ly. Ghi de
        frame cu chua kip xu ly (chi quan tam frame MOI NHAT, khong xep
        hang doi) - goi tu CameraManager._on_image(), phai re, khong
        duoc block."""
        with self._frame_lock:
            self._latest_frame = rgb_array

    def _worker(self):
        while self._running:
            with self._frame_lock:
                frame = self._latest_frame
                self._latest_frame = None

            if frame is None:
                threading.Event().wait(0.01)
                continue

            results = self.model(
                frame, classes=TRAFFIC_CLASS_IDS, conf=CONFIDENCE_THRESHOLD,
                verbose=False)[0]
            # box.xyxy da o toa do pixel goc cua anh dau vao (ultralytics
            # tu rescale ve do phan giai goc), khong can tinh lai.
            boxes = [tuple(map(int, box.xyxy[0])) for box in results.boxes]

            with self._result_lock:
                self._last_boxes = boxes

    def get_last_boxes(self):
        """Tra ve list (x1,y1,x2,y2) moi nhat, hoac None neu chua chay
        xong lan nao (giai doan warm-up - caller nen fail-open, khong
        loc gi ca). List rong [] (khac None) nghia la DA chay it nhat 1
        lan va khong thay vat the nao - caller nen tin va coi nhu khong
        co xe."""
        with self._result_lock:
            return self._last_boxes

    def stop(self):
        self._running = False
        self._thread.join(timeout=1.0)
