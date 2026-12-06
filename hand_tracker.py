"""Real-time multi-hand tracking with OpenVINO GPU/NPU/CPU acceleration and cv2.dnn fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Optional

import cv2 as cv
import numpy as np

_MODELS_DIR = Path(__file__).resolve().parent / "models"
if str(_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_MODELS_DIR))

from mp_handpose import MPHandPose  # noqa: E402
from mp_palmdet import MPPalmDet  # noqa: E402

try:
    import openvino as ov  # type: ignore
except ImportError:
    ov = None


HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Palm
    (0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17),
    # Thumb
    (1, 2), (2, 3), (3, 4),
    # Index
    (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12),
    # Ring
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (17, 18), (18, 19), (19, 20),
)

_PALM_LANDMARK_IDS = (0, 5, 9, 13, 17, 1, 2)
_GAMMA_LUT = np.array([((i / 255.0) ** (1.0 / 1.55)) * 255.0 for i in range(256)], dtype=np.uint8)


@dataclass
class HandDetection:
    """Detected 21-point hand landmarks in pixel space and 3D metric world space."""

    bbox: np.ndarray            # shape (4,) -> [x1, y1, x2, y2]
    landmarks: np.ndarray       # shape (21, 3) -> pixel (x, y, z)
    handedness: float           # raw model score: <=0.5 Left (unmirrored), >0.5 Right (unmirrored)
    confidence: float
    world_landmarks: Optional[np.ndarray] = None  # shape (21, 3) metric 3D


class _OVModelRunner:
    """Thin OpenVINO InferRequest wrapper matching cv2.dnn forward output order."""

    def __init__(self, compiled_model: "ov.CompiledModel") -> None:
        self._compiled = compiled_model
        self._request = compiled_model.create_infer_request()
        self._outputs = list(compiled_model.outputs)

    def infer(self, input_blob: np.ndarray) -> list[np.ndarray]:
        res = self._request.infer({0: np.ascontiguousarray(input_blob, dtype=np.float32)})
        return [res[out] for out in self._outputs]


class HandTracker:
    """Two-stage palm detector + 21-point 3D hand landmark estimator (GPU-accelerated via OpenVINO)."""

    def __init__(
        self,
        models_dir: Path | str | None = None,
        palm_score_threshold: float = 0.45,
        hand_conf_threshold: float = 0.68,
        prefer_gpu: bool = True,
    ) -> None:
        root = Path(models_dir) if models_dir else _MODELS_DIR
        palm_model = root / "palm_detection_mediapipe_2023feb.onnx"
        pose_model = root / "handpose_estimation_mediapipe_2023feb.onnx"

        if not palm_model.exists() or not pose_model.exists():
            raise FileNotFoundError(
                f"Missing ONNX models in {root}. Expected "
                f"{palm_model.name} and {pose_model.name}."
            )

        self._detector = MPPalmDet(
            modelPath=str(palm_model),
            nmsThreshold=0.3,
            scoreThreshold=palm_score_threshold,
        )
        self._estimator = MPHandPose(
            modelPath=str(pose_model),
            confThreshold=hand_conf_threshold,
        )

        self._ov_det: Optional[_OVModelRunner] = None
        self._ov_pose: Optional[_OVModelRunner] = None
        self.accelerator_label = "CPU:DNN"

        if prefer_gpu and ov is not None:
            try:
                core = ov.Core()
                cache_dir = root / ".ov_cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                core.set_property({"CACHE_DIR": str(cache_dir)})
                avail = list(core.available_devices)
                device = next((d for d in ("GPU.0", "GPU", "NPU", "CPU") if d in avail), "CPU")
                cfg = {"PERFORMANCE_HINT": "LATENCY"}
                det_cm = core.compile_model(str(palm_model), device, cfg)
                pose_cm = core.compile_model(str(pose_model), device, cfg)
                self._ov_det = _OVModelRunner(det_cm)
                self._ov_pose = _OVModelRunner(pose_cm)
                short = "GPU" if "GPU" in device else device
                self.accelerator_label = f"OV:{device}({short})"
            except Exception:
                self._ov_det = None
                self._ov_pose = None

        if self._ov_det is None:
            for net in (self._detector.model, self._estimator.model):
                try:
                    net.enableFusion(True)
                    net.enableWinograd(True)
                except Exception:
                    pass

        self._crop_hands: list[np.ndarray] = []
        self._track_streak = 0

    def _run_palm_detector(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self._ov_det is not None:
            h, w = frame_bgr.shape[:2]
            input_blob, pad_bias = self._detector._preprocess(frame_bgr)
            output_blob = self._ov_det.infer(input_blob)
            return self._detector._postprocess(output_blob, np.array([w, h]), pad_bias)
        return self._detector.infer(frame_bgr)

    def _run_hand_pose(self, frame_bgr: np.ndarray, palm: np.ndarray) -> Optional[np.ndarray]:
        if self._ov_pose is not None:
            input_blob, rotated_palm_bbox, angle, rotation_matrix, pad_bias = (
                self._estimator._preprocess(frame_bgr, palm)
            )
            output_blob = self._ov_pose.infer(input_blob)
            return self._estimator._postprocess(
                output_blob, rotated_palm_bbox, angle, rotation_matrix, pad_bias
            )
        return self._estimator.infer(frame_bgr, palm)

    @staticmethod
    def _palm_from_landmarks(landmarks: np.ndarray) -> np.ndarray:
        """Synthesize MPPalmDet output vector [x1, y1, x2, y2, 7x2 landmarks, score]."""
        pts = landmarks[list(_PALM_LANDMARK_IDS), :2]
        x1, y1 = np.min(pts, axis=0)
        x2, y2 = np.max(pts, axis=0)
        if x2 - x1 < 8.0:
            x1 -= 4.0
            x2 += 4.0
        if y2 - y1 < 8.0:
            y1 -= 4.0
            y2 += 4.0
        return np.r_[x1, y1, x2, y2, pts.reshape(-1), 1.0].astype(np.float32)

    @staticmethod
    def _to_detection(result: np.ndarray) -> HandDetection:
        return HandDetection(
            bbox=result[0:4].astype(np.float32),
            landmarks=result[4:67].reshape(21, 3).astype(np.float32),
            world_landmarks=result[67:130].reshape(21, 3).astype(np.float32),
            handedness=float(result[130]),
            confidence=float(result[131]),
        )

    def reset_tracking(self) -> None:
        self._crop_hands = []
        self._track_streak = 0

    def detect_hands(self, frame_bgr: np.ndarray, max_hands: int = 2) -> list[HandDetection]:
        """Detect up to max_hands using OpenVINO GPU + fast dual-hand ROI tracking."""
        detections: list[HandDetection] = []

        # Fast path when both hands are already locked; when < 2 hands are visible, run
        # GPU palm detector every frame (~11.4 ms) so a raised second hand is caught immediately.
        if len(self._crop_hands) == max_hands and self._track_streak < 6:
            ok_all = True
            tracked: list[HandDetection] = []
            for prev_lm in self._crop_hands:
                synthetic_palm = self._palm_from_landmarks(prev_lm)
                candidate = self._run_hand_pose(frame_bgr, synthetic_palm)
                if candidate is None or float(candidate[131]) < 0.72:
                    ok_all = False
                    break
                det = self._to_detection(candidate)
                if any(
                    float(np.linalg.norm(det.landmarks[9, :2] - prev.landmarks[9, :2])) < 35.0
                    for prev in tracked
                ):
                    ok_all = False
                    break
                tracked.append(det)
            if ok_all:
                detections = tracked
                self._track_streak += 1

        if not detections:
            palms = self._run_palm_detector(frame_bgr)
            active_img = frame_bgr
            if (palms is None or len(palms) == 0) and float(np.mean(frame_bgr[::4, ::4])) < 85.0:
                active_img = cv.LUT(frame_bgr, _GAMMA_LUT)
                palms = self._run_palm_detector(active_img)

            if palms is not None and len(palms) > 0:
                order = np.argsort(-palms[:, -1])
                for idx in order:
                    if len(detections) >= max_hands:
                        break
                    palm = palms[int(idx)]
                    palm_center = np.array([(palm[0] + palm[2]) * 0.5, (palm[1] + palm[3]) * 0.5])
                    if any(
                        float(np.linalg.norm(palm_center - d.landmarks[9, :2])) < 40.0
                        for d in detections
                    ):
                        continue
                    res = self._run_hand_pose(active_img, palm)
                    if res is not None:
                        detections.append(self._to_detection(res))
            self._track_streak = 0

        if not detections:
            self._crop_hands = []
            return []

        if len(self._crop_hands) == len(detections) and self._track_streak > 0:
            self._crop_hands = [
                0.72 * d.landmarks + 0.28 * prev
                for d, prev in zip(detections, self._crop_hands)
            ]
        else:
            self._crop_hands = [d.landmarks.copy() for d in detections]

        return detections

    def detect(self, frame_bgr: np.ndarray) -> Optional[HandDetection]:
        """Single-hand convenience wrapper."""
        hands = self.detect_hands(frame_bgr, max_hands=1)
        return hands[0] if hands else None


def draw_hand(
    frame: np.ndarray,
    detection: HandDetection,
    active_mode: str = "",
    label: str = "",
    color_bgr: tuple[int, int, int] = (0, 220, 255),
) -> None:
    """Draw skeleton connections, landmarks, role label, and active gesture highlights."""
    pts = detection.landmarks[:, :2].astype(np.int32)

    for a, b in HAND_CONNECTIONS:
        cv.line(frame, tuple(pts[a]), tuple(pts[b]), (190, 210, 230), 2, cv.LINE_AA)

    for idx, (x, y) in enumerate(pts):
        if idx in (4, 8, 12, 16, 20):
            tip_color = color_bgr if idx == 8 else (255, 180, 60)
            cv.circle(frame, (int(x), int(y)), 5, tip_color, -1, cv.LINE_AA)
            cv.circle(frame, (int(x), int(y)), 6, (20, 20, 20), 1, cv.LINE_AA)
        else:
            cv.circle(frame, (int(x), int(y)), 3, (80, 230, 140), -1, cv.LINE_AA)

    if active_mode in ("LEFT CLICK", "DRAGGING", "CLOSED HAND"):
        c = (0, 165, 255) if active_mode == "DRAGGING" else (0, 255, 130)
        cv.circle(frame, tuple(pts[9]), 13, c, 2, cv.LINE_AA)
    elif active_mode == "RIGHT CLICK":
        cv.line(frame, tuple(pts[5]), tuple(pts[8]), (255, 110, 200), 3, cv.LINE_AA)
        cv.line(frame, tuple(pts[9]), tuple(pts[12]), (255, 110, 200), 3, cv.LINE_AA)
    elif active_mode == "SCROLL":
        for a, b in ((5, 8), (9, 12), (13, 16)):
            cv.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 180, 40), 3, cv.LINE_AA)
    elif active_mode in ("PALM STOP", "STOP"):
        for a, b in ((5, 8), (9, 12), (13, 16), (17, 20)):
            cv.line(frame, tuple(pts[a]), tuple(pts[b]), (160, 175, 195), 2, cv.LINE_AA)

    if label:
        lx = max(6, int(pts[9][0]) - 46)
        ly = max(54, int(np.min(pts[:, 1])) - 8)
        cv.putText(frame, label, (lx, ly), cv.FONT_HERSHEY_SIMPLEX, 0.46, color_bgr, 2, cv.LINE_AA)
