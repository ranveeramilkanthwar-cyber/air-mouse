"""Real-time camera Air Mouse: 120 Hz spring physics + 3D gesture hand tracking."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Optional

import cv2 as cv
import numpy as np

from gesture_engine import GestureConfig, GestureMouseEngine, GestureStatus
from hand_tracker import HandTracker, draw_hand
from mouse_controller import MouseController


_CACHE_PATH = Path(__file__).resolve().parent / "camera_cache.json"
_PID_PATH = Path(__file__).resolve().parent / "air_mouse.pid"


def _claim_single_instance() -> None:
    """Terminate any stale previous air_mouse.py instance so only one owns the webcam."""
    my_pid = os.getpid()
    if _PID_PATH.exists():
        try:
            old_pid = int(_PID_PATH.read_text(encoding="utf-8").strip())
            if old_pid != my_pid and old_pid > 0:
                out = subprocess.run(
                    ["tasklist", "/FI", f"PID eq {old_pid}", "/FO", "CSV", "/NH"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if "python" in out.stdout.lower():
                    subprocess.run(
                        ["taskkill", "/F", "/PID", str(old_pid)],
                        capture_output=True,
                        timeout=2,
                    )
                    time.sleep(0.25)
        except Exception:
            pass
    try:
        _PID_PATH.write_text(str(my_pid), encoding="utf-8")
    except Exception:
        pass


def _release_single_instance() -> None:
    try:
        if _PID_PATH.exists() and _PID_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            _PID_PATH.unlink()
    except Exception:
        pass


def _load_cached_camera() -> Optional[tuple[int, int]]:
    try:
        data = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        return int(data["index"]), int(data["backend"])
    except Exception:
        return None


def _save_cached_camera(index: int, backend: int) -> None:
    try:
        _CACHE_PATH.write_text(
            json.dumps({"index": int(index), "backend": int(backend)}),
            encoding="utf-8",
        )
    except Exception:
        pass


def select_best_camera(width: int = 640, height: int = 480, max_index: int = 2) -> tuple[int, int]:
    """Probe available camera indices and return (index, backend) with highest live FPS."""
    cached = _load_cached_camera()
    if cached is not None:
        c_idx, c_backend = cached
        cap = cv.VideoCapture(c_idx, c_backend)
        if cap.isOpened():
            cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv.CAP_PROP_FPS, 30)
            ok, f = cap.read()
            if ok and f is not None:
                t0 = time.perf_counter()
                ok2, f2 = cap.read()
                dt = time.perf_counter() - t0
                cap.release()
                if ok2 and f2 is not None and dt < 0.25:
                    return c_idx, c_backend
            else:
                cap.release()
        else:
            cap.release()

    best_idx = 0
    best_backend = cv.CAP_ANY
    best_fps = -1.0
    for idx in range(max_index + 1):
        for backend in (cv.CAP_MSMF, cv.CAP_DSHOW):
            cap = cv.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv.CAP_PROP_FPS, 30)
            ok, f = cap.read()
            if not ok or f is None:
                cap.release()
                continue
            t0 = time.perf_counter()
            got = 0
            for _ in range(4):
                ok, f = cap.read()
                if ok and f is not None:
                    got += 1
                if time.perf_counter() - t0 > 0.65:
                    break
            dt = max(time.perf_counter() - t0, 1e-3)
            cap.release()
            fps = got / dt
            if fps > best_fps:
                best_fps = fps
                best_idx = idx
                best_backend = backend
            break

    _save_cached_camera(best_idx, best_backend)
    return best_idx, best_backend


class LatestFrameCamera:
    """Background camera reader keeping only the freshest frame, scaled for fast tracking."""

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        backend: Optional[int] = None,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self._cap, self.backend = self._open_capture(index, width, height, backend)
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _open_capture(
        index: int,
        width: int,
        height: int,
        preferred_backend: Optional[int] = None,
    ) -> tuple[cv.VideoCapture, int]:
        # Prefer MSMF with MJPG (unlocks 31+ FPS on Integrated Camera without BUFFERSIZE quirk)
        attempts: list[tuple[int, bool, int, int]] = [
            (cv.CAP_MSMF, True, 1280, 720),
            (cv.CAP_MSMF, True, width, height),
            (cv.CAP_MSMF, False, width, height),
            (cv.CAP_DSHOW, True, width, height),
            (cv.CAP_ANY, False, width, height),
        ]
        if preferred_backend is not None:
            attempts.sort(key=lambda item: 0 if item[0] == preferred_backend else 1)

        for backend, use_mjpg, req_w, req_h in attempts:
            cap = cv.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            if use_mjpg:
                cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv.CAP_PROP_FRAME_WIDTH, req_w)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, req_h)
            cap.set(cv.CAP_PROP_FPS, 30)
            if backend != cv.CAP_MSMF:
                cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, backend
            cap.release()
            time.sleep(0.1)
        raise RuntimeError(f"Could not open working camera stream for index {index}.")

    def _normalize_size(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w == self.width * 2:
            return np.ascontiguousarray(frame[::2, ::2])
        if w > self.width:
            scale = self.width / float(w)
            target_h = max(2, int(round(h * scale)))
            return cv.resize(frame, (self.width, target_h), interpolation=cv.INTER_NEAREST)
        return frame

    def _reader_loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                frame = self._normalize_size(frame)
                with self._lock:
                    self._latest_frame = frame
            else:
                time.sleep(0.004)

    def read(self, timeout_sec: float = 1.0) -> Optional[np.ndarray]:
        deadline = time.perf_counter() + timeout_sec
        while time.perf_counter() < deadline:
            with self._lock:
                if self._latest_frame is not None:
                    frame = self._latest_frame
                    self._latest_frame = None
                    return frame
            time.sleep(0.002)
        return None

    def switch_camera(self, new_index: int) -> bool:
        try:
            new_cap, new_backend = self._open_capture(new_index, self.width, self.height)
        except RuntimeError:
            return False

        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()

        self.index = new_index
        self.backend = new_backend
        self._cap = new_cap
        with self._lock:
            self._latest_frame = None
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        _save_cached_camera(new_index, new_backend)
        return True

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


_MODE_COLORS: dict[str, tuple[int, int, int]] = {
    "MOVE": (60, 220, 120),
    "STOP": (180, 190, 205),
    "SCROLL": (255, 180, 40),
    "LEFT CLICK": (0, 255, 130),
    "DRAGGING": (0, 165, 255),
    "DROP": (0, 230, 180),
    "RIGHT CLICK": (235, 110, 220),
    "PAUSED": (80, 80, 240),
    "NO HAND": (120, 120, 140),
    "IDLE": (160, 160, 180),
}


def _draw_roi_box(frame: np.ndarray, roi_norm: tuple[float, float, float, float]) -> None:
    h, w = frame.shape[:2]
    x1 = int(roi_norm[0] * w)
    y1 = int(roi_norm[1] * h)
    x2 = int(roi_norm[2] * w)
    y2 = int(roi_norm[3] * h)
    cv.rectangle(frame, (x1, y1), (x2, y2), (70, 130, 180), 1, cv.LINE_AA)

    corner = 16
    color = (0, 210, 255)
    for cx, cy, dx, dy in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv.line(frame, (cx, cy), (cx + dx * corner, cy), color, 2, cv.LINE_AA)
        cv.line(frame, (cx, cy), (cx, cy + dy * corner), color, 2, cv.LINE_AA)


def _draw_hud(
    frame: np.ndarray,
    status: GestureStatus,
    fps: float,
    cam_idx: int,
    mirror: bool,
    accel_label: str = "CPU",
) -> None:
    h, w = frame.shape[:2]
    _draw_roi_box(frame, status.roi_rect_norm)

    bar_top = min(40, h // 4)
    bar_bot = min(44, h // 4)
    frame[:bar_top] = (frame[:bar_top] >> 2) + 6
    frame[h - bar_bot :] = (frame[h - bar_bot :] >> 2) + 6

    badge_color = _MODE_COLORS.get(status.mode, (200, 200, 200))
    cv.circle(frame, (18, 20), 6, badge_color, -1, cv.LINE_AA)
    cv.putText(
        frame,
        f"{status.mode}",
        (32, 26),
        cv.FONT_HERSHEY_SIMPLEX,
        0.58,
        badge_color,
        2,
        cv.LINE_AA,
    )

    if status.event_banner:
        cv.putText(
            frame,
            status.event_banner,
            (w // 2 - 65, 26),
            cv.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )

    info_text = f"FPS {fps:4.1f} | Cam {cam_idx} | {'Mirror' if mirror else 'Raw'}"
    cv.putText(
        frame,
        info_text,
        (max(10, w - 225), 25),
        cv.FONT_HERSHEY_SIMPLEX,
        0.46,
        (210, 215, 225),
        1,
        cv.LINE_AA,
    )

    cv.putText(
        frame,
        "R-Close:Move | R-Open(Up/Dn):Scroll | L-Open:Click/Drag | L-Close:Right",
        (10, h - 25),
        cv.FONT_HERSHEY_SIMPLEX,
        0.38,
        (225, 230, 240),
        1,
        cv.LINE_AA,
    )
    cv.putText(
        frame,
        f"{accel_label} 120Hz | [Space]Pause [+/-]Sens [S]Size [T]Top [C]Cam [Q]Quit",
        (10, h - 7),
        cv.FONT_HERSHEY_SIMPLEX,
        0.36,
        (180, 190, 205),
        1,
        cv.LINE_AA,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time Camera Air Mouse")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index (default: 0 for built-in laptop camera; use -1 for auto-probe)",
    )
    parser.add_argument("--width", type=int, default=640, help="Target processing width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Requested capture height (default: 480)")
    parser.add_argument(
        "--preview-width",
        type=int,
        default=384,
        help="Small preview window width in pixels (default: 384)",
    )
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror flip")
    parser.add_argument("--no-preview", action="store_true", help="Run without camera preview window")
    parser.add_argument(
        "--no-topmost",
        action="store_true",
        help="Do not keep the small preview window always on top",
    )
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="Map cursor only to primary monitor instead of full virtual desktop",
    )
    return parser.parse_args()


def main() -> None:
    _claim_single_instance()
    args = parse_args()
    mirror = not args.no_mirror
    show_hud = True
    window_name = "Air Mouse - Hand Gesture Control"

    if args.camera >= 0:
        cam_idx, cam_backend = args.camera, cv.CAP_MSMF
    else:
        cam_idx, cam_backend = select_best_camera(args.width, args.height)

    print(f"Starting Air Mouse on laptop camera {cam_idx}...")
    mouse = MouseController(use_virtual_desktop=not args.primary_only)
    tracker = HandTracker()
    print(f"Hand tracker accelerator: {tracker.accelerator_label}")
    engine = GestureMouseEngine(mouse=mouse, config=GestureConfig())
    engine.physics.start()
    try:
        camera = LatestFrameCamera(
            index=cam_idx,
            width=args.width,
            height=args.height,
            backend=cam_backend,
        )
    except RuntimeError:
        # Fallback if requested index is unavailable
        cam_idx, cam_backend = select_best_camera(args.width, args.height)
        camera = LatestFrameCamera(
            index=cam_idx,
            width=args.width,
            height=args.height,
            backend=cam_backend,
        )

    first_frame = camera.read(timeout_sec=2.0)
    src_w = first_frame.shape[1] if first_frame is not None else args.width
    src_h = first_frame.shape[0] if first_frame is not None else args.height
    small_w = max(240, args.preview_width)
    small_h = max(135, int(round(small_w * (src_h / max(1, src_w)))))
    is_small = True
    topmost = not args.no_topmost

    if not args.no_preview:
        cv.namedWindow(window_name, cv.WINDOW_NORMAL)
        cv.resizeWindow(window_name, small_w, small_h)
        # Position small preview window in bottom-right of primary screen above taskbar
        try:
            import ctypes
            sw = ctypes.windll.user32.GetSystemMetrics(0)
            sh = ctypes.windll.user32.GetSystemMetrics(1)
            cv.moveWindow(window_name, max(0, sw - small_w - 24), max(0, sh - small_h - 76))
        except Exception:
            pass
        if topmost:
            cv.setWindowProperty(window_name, cv.WND_PROP_TOPMOST, 1)

    fps = 0.0
    prev_t = time.perf_counter()

    print("Air Mouse ready. Press Q or Esc in the preview window (or Ctrl+C here) to exit.")
    try:
        while True:
            frame = first_frame if first_frame is not None else camera.read(timeout_sec=1.0)
            first_frame = None
            if frame is None:
                continue

            if mirror:
                frame = cv.flip(frame, 1)

            h, w = frame.shape[:2]
            hands = tracker.detect_hands(frame, max_hands=2)
            status = engine.update(hands, w, h, mirrored=mirror)

            now = time.perf_counter()
            dt = max(now - prev_t, 1e-4)
            prev_t = now
            fps = fps * 0.85 + (1.0 / dt) * 0.15

            if not args.no_preview:
                if show_hud:
                    if status.right_hand is not None:
                        r_color = (60, 220, 120) if "MOVE" in status.right_label else (255, 180, 40)
                        draw_hand(
                            frame,
                            status.right_hand,
                            active_mode=status.mode if status.left_hand is None else "",
                            label=status.right_label,
                            color_bgr=r_color,
                        )
                    if status.left_hand is not None:
                        l_color = (235, 110, 220) if "R-CLICK" in status.left_label else (0, 225, 255)
                        draw_hand(
                            frame,
                            status.left_hand,
                            label=status.left_label,
                            color_bgr=l_color,
                        )
                    _draw_hud(frame, status, fps, camera.index, mirror, tracker.accelerator_label)

                cv.imshow(window_name, frame)
                key = cv.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("p"), ord("P"), ord(" ")):
                    engine.paused = not engine.paused
                    tracker.reset_tracking()
                elif key in (ord("m"), ord("M")):
                    mirror = not mirror
                    tracker.reset_tracking()
                elif key in (ord("h"), ord("H")):
                    show_hud = not show_hud
                elif key in (ord("s"), ord("S")):
                    is_small = not is_small
                    if is_small:
                        cv.resizeWindow(window_name, small_w, small_h)
                    else:
                        cv.resizeWindow(window_name, src_w, src_h)
                elif key in (ord("t"), ord("T")):
                    topmost = not topmost
                    cv.setWindowProperty(window_name, cv.WND_PROP_TOPMOST, 1 if topmost else 0)
                elif key in (ord("+"), ord("=")):
                    engine.adjust_sensitivity(-0.02)
                elif key in (ord("-"), ord("_")):
                    engine.adjust_sensitivity(+0.02)
                elif key in (ord("c"), ord("C")):
                    next_idx = (camera.index + 1) % 4
                    if not camera.switch_camera(next_idx):
                        camera.switch_camera(0)
                    tracker.reset_tracking()
                if cv.getWindowProperty(window_name, cv.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        engine.physics.stop()
        engine.reset()
        mouse.release_all()
        camera.release()
        cv.destroyAllWindows()
        _release_single_instance()
        print("Air Mouse stopped cleanly.")


if __name__ == "__main__":
    main()
