"""Orbbec Gemini 335 30 Hz RGB-D adaptive 3D ball-center tracker for G1 PC2 (g1-sdk311).

Upgrades over v1 surface-depth tracker:
  1. Adaptive 3D sphere-center estimation (zero per-ball recalibration across 4..28 cm balls):
     - "ray"        : Exact pinhole tangent-cone radius R_est from silhouette area + surface depth,
                      pushed inward along the optical ray to the true 3D sphere center.
     - "sphere_fit" : Uses R_est as radius prior and runs 4-step Gauss-Newton 3D hemisphere fitting
                      over all valid mask depth points (robust to partial occlusion / off-axis view).
     - "surface"    : Legacy front-surface point (kept for A/B comparison).
  2. Pluggable detector backends:
     - "hsv"  : Zero-dependency color segmentation (red/green/orange/yellow presets).
     - "yolo" : Optional lightweight YOLOv8n/YOLO11n (ultralytics or onnxruntime, COCO class 32
                'sports ball' or custom class) + foreground depth masking inside bbox.

Uses exact lab-calibrated 640x480 D2C intrinsics and 35-deg T_torso_color extrinsics:
  - fx=459.826782, fy=460.041077, cx=321.798218, cy=239.922607
  - T_torso_color optical center = (+101.633, 0, +402.900) mm rel torso_link, pitched down 35 deg.
Runs in a background thread at 30 Hz and exposes the latest valid xyz_torso (m), radius_m, and timestamp.
"""
import math
import threading
import time
import cv2
import numpy as np

# Lab-calibrated 640x480 D2C Color/Depth intrinsics
FX = 459.826782
FY = 460.041077
F_AVG = math.sqrt(FX * FY)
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


def estimate_sphere_center_cam(
    u_c: float,
    v_c: float,
    r_px: float,
    mask: np.ndarray,
    depth_mm: np.ndarray,
    min_depth_m: float = 0.22,
    max_depth_m: float = 2.50,
    min_radius_m: float = 0.015,
    max_radius_m: float = 0.160,
    center_mode: str = "ray",
):
    """Estimate 3D sphere center in camera optical frame (meters) and physical radius R_est (m).

    Returns (p_center_cam, r_est_m) or (None, 0.0) if depth is invalid.
    """
    h, w = depth_mm.shape
    u_i, v_i = int(round(u_c)), int(round(v_c))
    if not (0 <= u_i < w and 0 <= v_i < h) or r_px < 3.0:
        return None, 0.0

    # Inner core patch (0.35 * r_px) intersected with object mask to avoid background depth bleed
    r_core = max(3, int(round(r_px * 0.35)))
    y0, y1 = max(0, v_i - r_core), min(h, v_i + r_core + 1)
    x0, x1 = max(0, u_i - r_core), min(w, u_i + r_core + 1)
    d_patch = depth_mm[y0:y1, x0:x1]
    m_patch = mask[y0:y1, x0:x1] > 0

    d_lo, d_hi = int(min_depth_m * 1000.0), int(max_depth_m * 1000.0)
    valid = d_patch[m_patch & (d_patch > d_lo) & (d_patch < d_hi)]
    if len(valid) < 8:
        # Fallback to unmasked inner core if mask has small specular holes at center
        valid = d_patch[(d_patch > d_lo) & (d_patch < d_hi)]
    if len(valid) < 8:
        return None, 0.0

    z_surf = float(np.median(valid)) / 1000.0
    p_surf = np.array([(u_c - CX) * z_surf / FX, (v_c - CY) * z_surf / FY, z_surf], dtype=np.float64)
    d_surf = float(np.linalg.norm(p_surf))
    if d_surf < 1e-4:
        return None, 0.0
    u_hat = p_surf / d_surf

    # Exact perspective tangent-cone radius with off-axis ellipse area correction (cos^1.5 alpha).
    # For a circular core of 0.35*r_px, area-median chord depth is sqrt(1 - (0.35/sqrt(2))^2) = 0.969*R.
    cap_k = 0.969
    cos_alpha = max(float(u_hat[2]), 0.3)
    tan_th = (float(r_px) / F_AVG) * (cos_alpha ** 1.5)
    sin_th = tan_th / math.sqrt(1.0 + tan_th * tan_th)
    denom = max(1.0 - cap_k * sin_th, 0.15)
    r_est = float(np.clip(d_surf * sin_th / denom, min_radius_m, max_radius_m))

    if center_mode == "surface":
        return p_surf, r_est

    p_init = p_surf + (cap_k * r_est) * u_hat
    if center_mode == "ray":
        return p_init, r_est

    # "sphere_fit": Fixed-radius 3D hemisphere Gauss-Newton fit using R_est prior from RGB silhouette.
    # Eliminates front-hemisphere depth/radius degeneracy while robustly leveraging full 3D curvature.
    r_box = max(5, int(round(r_px * 1.05)))
    by0, by1 = max(0, v_i - r_box), min(h, v_i + r_box + 1)
    bx0, bx1 = max(0, u_i - r_box), min(w, u_i + r_box + 1)
    d_sub = depth_mm[by0:by1, bx0:bx1]
    m_sub = mask[by0:by1, bx0:bx1] > 0
    z_band = max(0.035, 1.35 * r_est)
    z_min_mm = max(d_lo, int((z_surf - 0.5 * z_band) * 1000.0))
    z_max_mm = min(d_hi, int((z_surf + z_band) * 1000.0))
    ys, xs = np.nonzero(m_sub & (d_sub >= z_min_mm) & (d_sub <= z_max_mm))
    if len(xs) < 20:
        return p_init, r_est

    # Subsample up to 240 evenly spaced pixels so runtime stays <0.3 ms on Orin NX
    if len(xs) > 240:
        step = max(1, len(xs) // 240)
        xs = xs[::step]
        ys = ys[::step]
    us = (xs + bx0).astype(np.float64)
    vs = (ys + by0).astype(np.float64)
    zs = d_sub[ys, xs].astype(np.float64) / 1000.0
    pts = np.stack([(us - CX) * zs / FX, (vs - CY) * zs / FY, zs], axis=1)

    c = p_init.copy()
    lam = 1e-2  # gentle damping toward ray estimate
    for _ in range(4):
        diff = c[None, :] - pts
        dist = np.linalg.norm(diff, axis=1)
        ok = dist > 1e-4
        if np.count_nonzero(ok) < 12:
            break
        res = dist[ok] - r_est
        # Huber-like robust weights against edge depth bleed
        delta_h = max(0.008, 0.25 * r_est)
        w_rob = np.where(np.abs(res) <= delta_h, 1.0, delta_h / np.abs(res))
        J = diff[ok] / dist[ok, None]
        Jw = J * w_rob[:, None]
        H = Jw.T @ J + lam * np.eye(3)
        g = Jw.T @ res + lam * (c - p_init)
        step_c = -np.linalg.solve(H, g)
        c += step_c
        if float(np.linalg.norm(step_c)) < 1e-4:
            break

    # Sanity guard: never deviate wildly from ray estimate
    if float(np.linalg.norm(c - p_init)) > max(0.03, 0.6 * r_est):
        return p_init, r_est
    return c, r_est


class Gemini335BallTracker:
    def __init__(
        self,
        color_preset: str = "red",
        min_area_px: int = 180,
        min_depth_m: float = 0.22,
        max_depth_m: float = 2.50,
        center_mode: str = "ray",
        backend: str = "hsv",
        yolo_model: str = "yolov8n.pt",
        yolo_classes=(32,),  # COCO 32 = sports ball
        yolo_conf: float = 0.30,
        min_radius_m: float = 0.015,
        max_radius_m: float = 0.160,
    ):
        if backend not in ("hsv", "yolo"):
            raise ValueError(f"Unsupported backend: {backend}")
        if center_mode not in ("ray", "sphere_fit", "surface"):
            raise ValueError(f"Unsupported center_mode: {center_mode}")
        self.backend = backend
        self.center_mode = center_mode
        self.hsv_ranges = HSV_PRESETS[color_preset]
        self.min_area_px = min_area_px
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.min_radius_m = min_radius_m
        self.max_radius_m = max_radius_m
        self.yolo_model_path = yolo_model
        self.yolo_classes = list(yolo_classes)
        self.yolo_conf = yolo_conf
        self._yolo = None

        self._lock = threading.Lock()
        self._xyz_torso = None
        self._radius_m = 0.0
        self._ts = 0.0
        self._running = False
        self._thread = None

    def _init_yolo_if_needed(self):
        if self.backend == "yolo" and self._yolo is None:
            from ultralytics import YOLO
            self._yolo = YOLO(self.yolo_model_path)
            print(f"[Gemini335] Loaded YOLO detector: {self.yolo_model_path} classes={self.yolo_classes}", flush=True)

    def start(self):
        self._init_yolo_if_needed()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def get_latest(self, max_age_s: float = 0.20):
        """Return (xyz_torso, age_s) if fresh detection exists, else (None, inf)."""
        xyz, _r, age = self.get_latest_full(max_age_s=max_age_s)
        return xyz, age

    def get_latest_full(self, max_age_s: float = 0.20):
        """Return (xyz_torso, radius_m, age_s) if fresh detection exists, else (None, 0.0, inf)."""
        with self._lock:
            if self._xyz_torso is None:
                return None, 0.0, float("inf")
            age = time.monotonic() - self._ts
            if age > max_age_s:
                return None, 0.0, age
            return self._xyz_torso.copy(), self._radius_m, age

    def _segment_hsv(self, bgr: np.ndarray):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in self.hsv_ranges:
            mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        area = float(cv2.contourArea(c))
        if area < self.min_area_px:
            return None
        m_obj = np.zeros_like(mask)
        cv2.drawContours(m_obj, [c], -1, 255, thickness=-1)
        M = cv2.moments(c)
        if M["m00"] > 1e-6:
            u_c = M["m10"] / M["m00"]
            v_c = M["m01"] / M["m00"]
        else:
            (u_c, v_c), _ = cv2.minEnclosingCircle(c)
        # Equivalent radius from filled area is immune to single-pixel contour spikes
        r_eq = math.sqrt(area / math.pi)
        return float(u_c), float(v_c), float(r_eq), m_obj

    def _segment_yolo(self, bgr: np.ndarray, depth_mm: np.ndarray):
        self._init_yolo_if_needed()
        res = self._yolo.predict(
            bgr, classes=self.yolo_classes, conf=self.yolo_conf, imgsz=320, verbose=False
        )
        if not res or len(res[0].boxes) == 0:
            return None
        boxes = res[0].boxes
        best = int(np.argmax(boxes.conf.cpu().numpy()))
        x1, y1, x2, y2 = boxes.xyxy[best].cpu().numpy()
        bw, bh = float(x2 - x1), float(y2 - y1)
        if bw < 8.0 or bh < 8.0:
            return None
        u_c = 0.5 * (x1 + x2)
        v_c = 0.5 * (y1 + y2)
        r_px = 0.5 * math.sqrt(bw * bh)
        # Build elliptical foreground mask inside bbox for clean depth sampling
        h, w = depth_mm.shape
        m_obj = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            m_obj,
            (int(round(u_c)), int(round(v_c))),
            (max(2, int(round(0.48 * bw))), max(2, int(round(0.48 * bh)))),
            0.0, 0.0, 360.0, 255, thickness=-1,
        )
        return float(u_c), float(v_c), float(r_px), m_obj

    def detect_ball_full(self, bgr: np.ndarray, depth_mm: np.ndarray):
        """Run detection + adaptive 3D sphere-center estimation.

        Returns (xyz_torso, radius_m) or (None, 0.0).
        """
        seg = self._segment_hsv(bgr) if self.backend == "hsv" else self._segment_yolo(bgr, depth_mm)
        if seg is None:
            return None, 0.0
        u_c, v_c, r_px, m_obj = seg
        p_cam, r_est = estimate_sphere_center_cam(
            u_c=u_c,
            v_c=v_c,
            r_px=r_px,
            mask=m_obj,
            depth_mm=depth_mm,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
            min_radius_m=self.min_radius_m,
            max_radius_m=self.max_radius_m,
            center_mode=self.center_mode,
        )
        if p_cam is None:
            return None, 0.0
        p_h = np.array([p_cam[0], p_cam[1], p_cam[2], 1.0], dtype=np.float64)
        return (T_TORSO_COLOR @ p_h)[:3], r_est

    def _detect_ball_torso(self, bgr: np.ndarray, depth_mm: np.ndarray):
        xyz, _ = self.detect_ball_full(bgr, depth_mm)
        return xyz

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
        print(
            f"[Gemini335] 640x480@30fps D2C pipeline started "
            f"(backend={self.backend}, center_mode={self.center_mode}).",
            flush=True,
        )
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
                xyz, r_est = self.detect_ball_full(bgr, depth_mm)
                if xyz is not None:
                    with self._lock:
                        self._xyz_torso = xyz
                        self._radius_m = r_est
                        self._ts = time.monotonic()
        finally:
            pipeline.stop()
            print("[Gemini335] Pipeline stopped.", flush=True)
