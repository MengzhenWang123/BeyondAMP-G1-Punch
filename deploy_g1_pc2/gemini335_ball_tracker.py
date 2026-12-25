"""Orbbec Gemini 335 30 Hz RGB-D target ball detector for G1 PC2 (g1-sdk311).

Uses exact lab-calibrated 640x480 D2C intrinsics and 35-deg T_torso_color extrinsics:
  - fx=459.826782, fy=460.041077, cx=321.798218, cy=239.922607
  - T_torso_color optical center = (+101.633, 0, +402.900) mm rel torso_link, pitched down 35 deg.
Runs in a background thread at 30 Hz and exposes the latest valid xyz_torso (m) + timestamp.
"""
import threading
import time
import cv2
import numpy as np

# Lab-calibrated 640x480 D2C Color/Depth intrinsics
FX = 459.826782
FY = 460.041077
CX = 321.798218
CY = 239.922607

# Lab-calibrated Color optical frame -> torso_link (35-deg downward mount)
T_TORSO_COLOR = np.array([
    [ 0.0, -0.5735761644,  0.8191522347, 0.101633],
    [-1.0,  0.0,           0.0,          0.0     ],
    [ 0.0, -0.8191522347, -0.5735761644, 0.402900],
    [ 0.0,  0.0,           0.0,          1.0     ],
], dtype=np.float64)

# Default HSV color presets (tune on-site for your foam ball color!)
HSV_PRESETS = {
    "red":    [((0, 120, 80), (10, 255, 255)), ((170, 120, 80), (180, 255, 255))],
    "green":  [((35, 90, 70), (85, 255, 255))],
    "orange": [((8, 130, 90), (24, 255, 255))],
    "yellow": [((22, 110, 90), (36, 255, 255))],
}


class Gemini335BallTracker:
    def __init__(self, color_preset: str = "red", min_area_px: int = 250, min_depth_m: float = 0.22, max_depth_m: float = 0.90):
        self.hsv_ranges = HSV_PRESETS[color_preset]
        self.min_area_px = min_area_px
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self._lock = threading.Lock()
        self._xyz_torso = None
        self._ts = 0.0
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def get_latest(self, max_age_s: float = 0.20):
        """Return (xyz_torso, age_s) if fresh detection exists, else (None, inf)."""
        with self._lock:
            if self._xyz_torso is None:
                return None, float("inf")
            age = time.monotonic() - self._ts
            if age > max_age_s:
                return None, age
            return self._xyz_torso.copy(), age

    def _detect_ball_torso(self, bgr: np.ndarray, depth_mm: np.ndarray):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in self.hsv_ranges:
            mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < self.min_area_px:
            return None
        (u_f, v_f), rad = cv2.minEnclosingCircle(c)
        u, v = int(round(u_f)), int(round(v_f))
        h, w = depth_mm.shape
        r_roi = max(3, int(rad * 0.45))
        patch = depth_mm[max(0, v - r_roi):min(h, v + r_roi + 1), max(0, u - r_roi):min(w, u + r_roi + 1)]
        valid = patch[(patch > int(self.min_depth_m * 1000)) & (patch < int(self.max_depth_m * 1000))]
        if len(valid) < 8:
            return None
        z = float(np.median(valid)) / 1000.0
        p_color = np.array([(u - CX) * z / FX, (v - CY) * z / FY, z, 1.0], dtype=np.float64)
        return (T_TORSO_COLOR @ p_color)[:3]

    def _loop(self):
        import pyorbbecsdk as ob
        pipeline = ob.Pipeline()
        cfg = ob.Config()
        c_profs = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        d_profs = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        c_prof = c_profs.get_video_stream_profile(640, 480, ob.OBFormat.YUYV, 30)
        d_prof = d_profs.get_video_stream_profile(640, 480, ob.OBFormat.Y16, 30)
        cfg.enable_stream(c_prof)
        cfg.enable_stream(d_prof)
        cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        align = ob.AlignFilter(ob.OBStreamType.COLOR_STREAM)
        pipeline.enable_frame_sync()
        pipeline.start(cfg)
        print("[Gemini335] 640x480@30fps D2C pipeline started.", flush=True)
        try:
            while self._running:
                frames = pipeline.wait_for_frames(100)
                if frames is None:
                    continue
                frames = align.process(frames)
                if frames is None:
                    continue
                fs = frames.as_frame_set()
                cf, df = fs.get_color_frame(), fs.get_depth_frame()
                if cf is None or df is None:
                    continue
                yuyv = np.frombuffer(cf.get_data(), dtype=np.uint8).reshape(480, 640, 2)
                bgr = cv2.cvtColor(yuyv, cv2.COLOR_YUV2BGR_YUYV)
                depth_mm = np.frombuffer(df.get_data(), dtype=np.uint16).reshape(480, 640)
                xyz = self._detect_ball_torso(bgr, depth_mm)
                if xyz is not None:
                    with self._lock:
                        self._xyz_torso = xyz
                        self._ts = time.monotonic()
        finally:
            pipeline.stop()
            print("[Gemini335] Pipeline stopped.", flush=True)
