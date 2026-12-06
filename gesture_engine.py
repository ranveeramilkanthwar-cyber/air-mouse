"""Whole-palm two-hand gesture engine, One-Euro smoother, and 120 Hz spring physics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional, Sequence, Union

import numpy as np

from hand_tracker import HandDetection
from mouse_controller import MouseController
from physics_cursor import PhysicsConfig, PhysicsCursor


def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def _dist3d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:3] - b[:3]))


def _joint_cos_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return cosine of angle ABC in 3D (-1.0 = straight 180 deg, +1.0 = folded 0 deg)."""
    v1 = a[:3] - b[:3]
    v2 = c[:3] - b[:3]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


class _LowPassFilter:
    def __init__(self) -> None:
        self._y: Optional[float] = None

    def reset(self) -> None:
        self._y = None

    def filter(self, value: float, alpha: float) -> float:
        if self._y is None:
            self._y = value
        else:
            self._y = alpha * value + (1.0 - alpha) * self._y
        return self._y


class OneEuroFilter2D:
    """Adaptive 2D low-pass filter returning smoothed position and velocity."""

    def __init__(
        self,
        min_cutoff: float = 0.85,
        beta: float = 22.0,
        d_cutoff: float = 1.5,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_filt = _LowPassFilter()
        self._y_filt = _LowPassFilter()
        self._dx_filt = _LowPassFilter()
        self._dy_filt = _LowPassFilter()
        self._prev_x: Optional[float] = None
        self._prev_y: Optional[float] = None
        self._prev_t: Optional[float] = None

    def reset(self) -> None:
        self._x_filt.reset()
        self._y_filt.reset()
        self._dx_filt.reset()
        self._dy_filt.reset()
        self._prev_x = None
        self._prev_y = None
        self._prev_t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x: float, y: float, now: float) -> tuple[float, float, float, float]:
        """Return (filtered_x, filtered_y, vel_x, vel_y) in normalized coords/sec."""
        if self._prev_t is None or self._prev_x is None or self._prev_y is None:
            self._prev_t = now
            self._prev_x = x
            self._prev_y = y
            return (
                self._x_filt.filter(x, 1.0),
                self._y_filt.filter(y, 1.0),
                0.0,
                0.0,
            )

        dt = max(1.0 / 240.0, min(0.1, now - self._prev_t))
        self._prev_t = now

        dx = (x - self._prev_x) / dt
        dy = (y - self._prev_y) / dt
        self._prev_x = x
        self._prev_y = y

        alpha_d = self._alpha(self.d_cutoff, dt)
        edx = self._dx_filt.filter(dx, alpha_d)
        edy = self._dy_filt.filter(dy, alpha_d)
        speed = math.hypot(edx, edy)

        cutoff = self.min_cutoff + self.beta * speed
        alpha = self._alpha(cutoff, dt)
        return self._x_filt.filter(x, alpha), self._y_filt.filter(y, alpha), edx, edy


@dataclass
class GestureConfig:
    """Tunable thresholds and ROI margins for Two-Hand Whole-Palm Air Mouse."""

    roi_margin_x: float = 0.20
    roi_margin_top: float = 0.16
    roi_margin_bottom: float = 0.22
    open_palm_on: float = 0.56
    open_palm_off: float = 0.42
    palm_ema_alpha: float = 0.72
    left_open_confirm_sec: float = 0.025
    drag_hold_sec: float = 0.28
    left_closed_confirm_sec: float = 0.035
    cross_action_guard_sec: float = 0.32
    right_click_cooldown_sec: float = 0.30
    hover_deadband_norm: float = 0.0026
    scroll_gain: float = 1150.0
    scroll_deadzone: float = 0.0045
    lost_hand_grace_frames: int = 5


@dataclass
class GestureStatus:
    """Per-frame output describing the active gesture, hand roles, and HUD metadata."""

    mode: str
    cursor_norm: Optional[tuple[float, float]] = None
    event_banner: str = ""
    roi_rect_norm: tuple[float, float, float, float] = (0.20, 0.16, 0.80, 0.78)
    right_hand: Optional[HandDetection] = None
    left_hand: Optional[HandDetection] = None
    right_label: str = ""
    left_label: str = ""


class GestureMouseEngine:
    """Pure Two-Hand Whole-Palm Air Mouse (Open vs Closed Palm only):
    - Right Hand Closed Palm: Move cursor smoothly (120 Hz spring physics)
    - Right Hand Open Palm: Hold still to Stop; move Up/Down for inertial Scroll
    - Left Hand Open Palm: Left Click (quick) / Drag & Drop (hold while moving Right Hand)
    - Left Hand Closed Palm: Right Click
    """

    def __init__(
        self,
        mouse: MouseController,
        config: Optional[GestureConfig] = None,
        physics_config: Optional[PhysicsConfig] = None,
    ) -> None:
        self.mouse = mouse
        self.cfg = config or GestureConfig()
        self.physics = PhysicsCursor(mouse=mouse, config=physics_config)
        self.paused = False

        self._smoother = OneEuroFilter2D()
        self._hover_anchor: Optional[tuple[float, float]] = None
        self._last_norm_pos: Optional[tuple[float, float]] = None
        self._last_update_t: Optional[float] = None

        # Right-hand state
        self._right_open_ema: Optional[float] = None
        self._right_is_open: Optional[bool] = None
        self._right_lost_frames = 0
        self._right_open_frames = 0
        self._right_open_prev_y: Optional[float] = None

        # Left-hand state
        self._left_open_ema: Optional[float] = None
        self._left_is_open: Optional[bool] = None
        self._left_lost_frames = 0

        self._left_open_candidate_since: Optional[float] = None
        self._left_open_active = False
        self._left_open_start_t = 0.0
        self._dragging = False
        self._block_right_click_until = -10.0

        self._left_closed_candidate_since: Optional[float] = None
        self._left_right_fired = False
        self._last_right_click = -10.0
        self._block_left_click_until = -10.0

        self._banner_text = ""
        self._banner_until = 0.0

    def roi_bounds(self) -> tuple[float, float, float, float]:
        """Return (x_min, y_min, x_max, y_max) in normalized [0, 1] camera coords."""
        x1 = min(max(self.cfg.roi_margin_x, 0.05), 0.42)
        x2 = 1.0 - x1
        y1 = min(max(self.cfg.roi_margin_top, 0.05), 0.35)
        y2 = max(y1 + 0.20, 1.0 - min(max(self.cfg.roi_margin_bottom, 0.05), 0.40))
        return x1, y1, x2, y2

    def adjust_sensitivity(self, delta: float) -> None:
        """Increase (<0 margin) or decrease (>0 margin) pointer sensitivity."""
        self.cfg.roi_margin_x = min(max(self.cfg.roi_margin_x + delta, 0.06), 0.36)
        self.cfg.roi_margin_top = min(max(self.cfg.roi_margin_top + delta * 0.8, 0.05), 0.30)
        self.cfg.roi_margin_bottom = min(max(self.cfg.roi_margin_bottom + delta * 0.8, 0.08), 0.35)
        self._set_banner(f"Sensitivity ROI margin: {self.cfg.roi_margin_x:.2f}", 1.2)

    def _set_banner(self, text: str, duration: float = 0.9) -> None:
        self._banner_text = text
        self._banner_until = time.perf_counter() + duration

    def _current_banner(self, now: float) -> str:
        return self._banner_text if now < self._banner_until else ""

    def reset(self) -> None:
        """Release any held buttons and reset transient gesture and physics states."""
        self.mouse.release_all()
        self.physics.reset()
        self._smoother.reset()
        self._hover_anchor = None
        self._right_open_ema = None
        self._right_is_open = None
        self._right_open_frames = 0
        self._right_open_prev_y = None
        self._left_open_ema = None
        self._left_is_open = None
        self._left_open_candidate_since = None
        self._left_open_active = False
        self._dragging = False
        self._left_closed_candidate_since = None
        self._left_right_fired = False

    @staticmethod
    def _finger_extension_score(
        lm: np.ndarray,
        wlm: Optional[np.ndarray],
        mcp: int,
        pip: int,
        dip: int,
        tip: int,
    ) -> float:
        """Compute continuous [0, 1] extension score for one finger."""
        if wlm is not None:
            cos_pip = _joint_cos_3d(wlm[mcp], wlm[pip], wlm[dip])
            cos_dip = _joint_cos_3d(wlm[pip], wlm[dip], wlm[tip])
            ang_score = float(np.clip((-cos_pip - 0.15) / 0.70, 0.0, 1.0))
            dip_score = float(np.clip((-cos_dip - 0.10) / 0.75, 0.0, 1.0))
            rad_ratio = _dist3d(wlm[tip], wlm[0]) / max(_dist3d(wlm[pip], wlm[0]), 1e-5)
            rad_score = float(np.clip((rad_ratio - 0.98) / 0.20, 0.0, 1.0))
            return rad_score * (0.25 + 0.75 * (0.70 * ang_score + 0.30 * dip_score))

        wrist = lm[0]
        r_wrist = _dist2d(lm[tip], wrist) / max(_dist2d(lm[pip], wrist), 1e-3)
        r_mcp = _dist2d(lm[tip], lm[mcp]) / max(_dist2d(lm[pip], lm[mcp]), 1e-3)
        s1 = float(np.clip((r_wrist - 0.98) / 0.24, 0.0, 1.0))
        s2 = float(np.clip((r_mcp - 0.96) / 0.24, 0.0, 1.0))
        return s1 * (0.30 + 0.70 * s2)

    @classmethod
    def _hand_openness_score(cls, det: HandDetection) -> float:
        """Compute whole-palm openness in [0, 1] across all 4 fingers."""
        joints = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
        scores = [
            cls._finger_extension_score(det.landmarks, det.world_landmarks, m, p, d, t)
            for m, p, d, t in joints
        ]
        return float(sum(scores) * 0.25)

    def _update_palm_open_state(self, det: HandDetection, is_right_hand: bool) -> bool:
        """Smooth openness score with EMA and apply Schmitt-trigger hysteresis."""
        raw = self._hand_openness_score(det)
        alpha = self.cfg.palm_ema_alpha

        if is_right_hand:
            if self._right_open_ema is None or self._right_is_open is None:
                self._right_open_ema = raw
                self._right_is_open = raw >= 0.50
            else:
                self._right_open_ema = alpha * raw + (1.0 - alpha) * self._right_open_ema
                if self._right_is_open and self._right_open_ema <= self.cfg.open_palm_off:
                    self._right_is_open = False
                elif not self._right_is_open and self._right_open_ema >= self.cfg.open_palm_on:
                    self._right_is_open = True
            return self._right_is_open

        if self._left_open_ema is None or self._left_is_open is None:
            self._left_open_ema = raw
            self._left_is_open = raw >= 0.50
        else:
            self._left_open_ema = alpha * raw + (1.0 - alpha) * self._left_open_ema
            if self._left_is_open and self._left_open_ema <= self.cfg.open_palm_off:
                self._left_is_open = False
            elif not self._left_is_open and self._left_open_ema >= self.cfg.open_palm_on:
                self._left_is_open = True
        return self._left_is_open

    @staticmethod
    def _is_user_right_hand(det: HandDetection, mirrored: bool) -> bool:
        return det.handedness <= 0.5 if mirrored else det.handedness > 0.5

    @classmethod
    def _assign_hands(
        cls,
        hands: Sequence[HandDetection],
        mirrored: bool,
    ) -> tuple[Optional[HandDetection], Optional[HandDetection]]:
        """Assign detected hands cleanly to (right_hand, left_hand) without collisions."""
        if not hands:
            return None, None
        if len(hands) == 1:
            d = hands[0]
            return (d, None) if cls._is_user_right_hand(d, mirrored) else (None, d)

        h0, h1 = hands[0], hands[1]
        r0 = cls._is_user_right_hand(h0, mirrored)
        r1 = cls._is_user_right_hand(h1, mirrored)
        if r0 != r1:
            return (h0, h1) if r0 else (h1, h0)

        x0, x1 = float(h0.landmarks[9][0]), float(h1.landmarks[9][0])
        if mirrored:
            return (h0, h1) if x0 >= x1 else (h1, h0)
        return (h0, h1) if x0 <= x1 else (h1, h0)

    def _map_to_screen_norm(self, px: float, py: float, frame_w: int, frame_h: int) -> tuple[float, float]:
        x1, y1, x2, y2 = self.roi_bounds()
        nx = ((px / max(1, frame_w)) - x1) / max(1e-4, x2 - x1)
        ny = ((py / max(1, frame_h)) - y1) / max(1e-4, y2 - y1)
        return min(max(nx, 0.0), 1.0), min(max(ny, 0.0), 1.0)

    def _sync_physics_if_unthreaded(self, now: float) -> None:
        dt = 1.0 / 60.0 if self._last_update_t is None else max(1.0 / 240.0, now - self._last_update_t)
        self._last_update_t = now
        if not self.physics._running:
            self.physics.step(dt)

    def _finish_left_open_action(self, now: float) -> str:
        if self._dragging:
            self.mouse.set_left_button(False)
            self._dragging = False
            self._set_banner("DROP", 0.60)
            result_mode = "DROP"
        else:
            self.mouse.left_click()
            self._set_banner("LEFT CLICK", 0.65)
            result_mode = "LEFT CLICK"
        self._left_open_active = False
        self._left_open_candidate_since = None
        self._block_right_click_until = now + self.cfg.cross_action_guard_sec
        return result_mode

    def update(
        self,
        detections: Union[Sequence[HandDetection], HandDetection, None],
        frame_w: int,
        frame_h: int,
        mirrored: bool = True,
    ) -> GestureStatus:
        """Process detected hands using whole-palm Open/Closed rules only."""
        now = time.perf_counter()
        roi = self.roi_bounds()

        if detections is None:
            hands: list[HandDetection] = []
        elif isinstance(detections, HandDetection):
            hands = [detections]
        else:
            hands = list(detections)

        if self.paused:
            if self._dragging or self.mouse.left_down:
                self.reset()
            self.physics.freeze()
            return GestureStatus(mode="PAUSED", event_banner=self._current_banner(now), roi_rect_norm=roi)

        right_det, left_det = self._assign_hands(hands, mirrored=mirrored)

        if right_det is None:
            self._right_lost_frames += 1
            if self._right_lost_frames >= self.cfg.lost_hand_grace_frames:
                self._right_open_ema = None
                self._right_is_open = None
                self._right_open_frames = 0
                self._right_open_prev_y = None
                self._hover_anchor = None
                self._smoother.reset()
                self.physics.freeze()
        else:
            self._right_lost_frames = 0

        left_action_mode = ""
        if left_det is None:
            self._left_lost_frames += 1
            if self._left_lost_frames >= 2 and self._left_open_active:
                left_action_mode = self._finish_left_open_action(now)
            if self._left_lost_frames >= self.cfg.lost_hand_grace_frames:
                self._left_open_ema = None
                self._left_is_open = None
                self._left_open_candidate_since = None
                self._left_closed_candidate_since = None
                self._left_right_fired = False
        else:
            self._left_lost_frames = 0

        right_label = ""
        left_label = ""
        allow_right_move = True

        # 1. Left Hand -> Open Palm (Left Click / Drag), Closed Palm (Right Click)
        if left_det is not None:
            left_is_open = self._update_palm_open_state(left_det, is_right_hand=False)

            if left_is_open:
                self._left_closed_candidate_since = None
                self._left_right_fired = False

                if not self._left_open_active and now >= self._block_left_click_until:
                    if self._left_open_candidate_since is None:
                        self._left_open_candidate_since = now
                    if (now - self._left_open_candidate_since) >= self.cfg.left_open_confirm_sec:
                        self._left_open_active = True
                        self._left_open_start_t = now
                        self._dragging = False

                if self._left_open_active:
                    if not self._dragging and (now - self._left_open_start_t) >= self.cfg.drag_hold_sec:
                        self._dragging = True
                        self.mouse.set_left_button(True)
                        self._set_banner("DRAG START", 0.70)

                    if self._dragging:
                        left_label = "LEFT: DRAGGING"
                        left_action_mode = "DRAGGING"
                        allow_right_move = True
                    else:
                        left_label = "LEFT: L-CLICK"
                        left_action_mode = "LEFT CLICK"
                        allow_right_move = False
                else:
                    left_label = "LEFT: OPEN"
            else:
                if self._left_open_active:
                    left_action_mode = self._finish_left_open_action(now)
                    left_label = "LEFT: CLOSE"
                else:
                    self._left_open_candidate_since = None
                    allow_right_move = False
                    if (
                        not self._left_right_fired
                        and now >= self._block_right_click_until
                        and (now - self._last_right_click) >= self.cfg.right_click_cooldown_sec
                    ):
                        if self._left_closed_candidate_since is None:
                            self._left_closed_candidate_since = now
                        elif (now - self._left_closed_candidate_since) >= self.cfg.left_closed_confirm_sec:
                            self.mouse.right_click()
                            self._left_right_fired = True
                            self._last_right_click = now
                            self._block_left_click_until = now + self.cfg.cross_action_guard_sec
                            self._set_banner("RIGHT CLICK", 0.75)
                    left_action_mode = "RIGHT CLICK"
                    left_label = "LEFT: R-CLICK"

        # 2. Right Hand -> Closed Palm (Move Cursor), Open Palm (Stop / Up-Down Scroll)
        right_mode = ""
        if right_det is not None:
            right_is_open = self._update_palm_open_state(right_det, is_right_hand=True)
            if right_is_open:
                self._smoother.reset()
                self._hover_anchor = None
                self.physics.freeze()

                curr_y = float(right_det.landmarks[9][1]) / max(1, frame_h)
                self._right_open_frames += 1
                scrolled = False
                if (
                    not left_action_mode
                    and self._right_open_frames >= 2
                    and self._right_open_prev_y is not None
                ):
                    dy = curr_y - self._right_open_prev_y
                    if abs(dy) > self.cfg.scroll_deadzone:
                        self.physics.add_scroll_impulse(-dy * self.cfg.scroll_gain, 0.0)
                        scrolled = True
                self._right_open_prev_y = curr_y

                if scrolled:
                    right_label = "RIGHT: SCROLL"
                    right_mode = "SCROLL"
                else:
                    right_label = "RIGHT: STOP/SCROLL"
                    right_mode = "STOP"
            else:
                self._right_open_frames = 0
                self._right_open_prev_y = None
                right_label = "RIGHT: MOVE"
                if allow_right_move:
                    raw_nx, raw_ny = self._map_to_screen_norm(
                        float(right_det.landmarks[9][0]),
                        float(right_det.landmarks[9][1]),
                        frame_w,
                        frame_h,
                    )
                    fx, fy, vx, vy = self._smoother.filter(raw_nx, raw_ny, now)
                    if self._hover_anchor is None:
                        self._hover_anchor = (fx, fy)
                        self._last_norm_pos = (fx, fy)
                        self.physics.set_target(fx, fy, vx, vy)
                    elif (
                        math.hypot(fx - self._hover_anchor[0], fy - self._hover_anchor[1])
                        < self.cfg.hover_deadband_norm
                    ):
                        self.physics.freeze()
                    else:
                        self._hover_anchor = (fx, fy)
                        self._last_norm_pos = (fx, fy)
                        self.physics.set_target(fx, fy, vx, vy)
                    right_mode = "MOVE"
                else:
                    self.physics.freeze()

        self._sync_physics_if_unthreaded(now)
        mode = left_action_mode or right_mode or ("NO HAND" if not hands else "IDLE")

        return GestureStatus(
            mode=mode,
            cursor_norm=self.physics.current_pos() or self._last_norm_pos,
            event_banner=self._current_banner(now),
            roi_rect_norm=roi,
            right_hand=right_det,
            left_hand=left_det,
            right_label=right_label,
            left_label=left_label,
        )
