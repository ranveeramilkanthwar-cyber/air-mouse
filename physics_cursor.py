"""120 Hz critically-damped spring-damper cursor & inertial scroll physics engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Optional

from mouse_controller import MouseController


@dataclass
class PhysicsConfig:
    """Parameters controlling spring cursor feel and scroll inertia."""

    natural_freq: float = 56.0      # rad/s (critically damped: zeta = 1.0, ~84ms settle)
    velocity_lead_sec: float = 0.026
    max_lead_norm: float = 0.045
    deadzone_norm: float = 0.0004
    tick_hz: float = 120.0
    scroll_friction: float = 10.0   # 1/s exponential damping for scroll inertia
    scroll_min_step: float = 8.0    # minimum wheel delta before sending SendInput


class PhysicsCursor:
    """Runs a high-refresh critically-damped spring loop for ultra-smooth cursor motion."""

    def __init__(
        self,
        mouse: MouseController,
        config: Optional[PhysicsConfig] = None,
    ) -> None:
        self.mouse = mouse
        self.cfg = config or PhysicsConfig()
        self._lock = threading.Lock()

        # Normalized [0, 1] screen state
        self._initialized = False
        self._active = False
        self._pos_x = 0.5
        self._pos_y = 0.5
        self._vel_x = 0.0
        self._vel_y = 0.0
        self._target_x = 0.5
        self._target_y = 0.5
        self._last_sent_x = -1.0
        self._last_sent_y = -1.0

        # Scroll inertia state (wheel units per second)
        self._scroll_vx = 0.0
        self._scroll_vy = 0.0
        self._scroll_acc_x = 0.0
        self._scroll_acc_y = 0.0

        self._running = False
        self._thread: Optional[threading.Thread] = None

    def current_pos(self) -> Optional[tuple[float, float]]:
        with self._lock:
            if not self._initialized:
                return None
            return self._pos_x, self._pos_y

    def set_target(
        self,
        nx: float,
        ny: float,
        vx: float = 0.0,
        vy: float = 0.0,
    ) -> None:
        """Update spring target in normalized [0, 1] space with clamped velocity lead."""
        lead_x = max(-self.cfg.max_lead_norm, min(self.cfg.max_lead_norm, vx * self.cfg.velocity_lead_sec))
        lead_y = max(-self.cfg.max_lead_norm, min(self.cfg.max_lead_norm, vy * self.cfg.velocity_lead_sec))
        tx = min(max(nx + lead_x, 0.0), 1.0)
        ty = min(max(ny + lead_y, 0.0), 1.0)

        with self._lock:
            if not self._initialized:
                self._pos_x = nx
                self._pos_y = ny
                self._vel_x = 0.0
                self._vel_y = 0.0
                self._initialized = True
            self._target_x = tx
            self._target_y = ty
            self._active = True

    def freeze(self) -> None:
        """Stop cursor movement cleanly in place without snapping back."""
        with self._lock:
            self._target_x = self._pos_x
            self._target_y = self._pos_y
            self._vel_x = 0.0
            self._vel_y = 0.0
            self._active = False

    def reset(self) -> None:
        """Reset cursor & scroll momentum state."""
        with self._lock:
            self._vel_x = 0.0
            self._vel_y = 0.0
            self._active = False
            self._scroll_vx = 0.0
            self._scroll_vy = 0.0
            self._scroll_acc_x = 0.0
            self._scroll_acc_y = 0.0

    def add_scroll_impulse(self, wheel_dy: float, wheel_dx: float = 0.0) -> None:
        """Feed scroll impulse into the inertial scroll damper."""
        with self._lock:
            # Blend instantaneous motion into scroll velocity for smooth momentum
            self._scroll_vy = self._scroll_vy * 0.45 + wheel_dy * 16.0
            self._scroll_vx = self._scroll_vx * 0.45 + wheel_dx * 16.0

    def step(self, dt: float) -> None:
        """Advance cursor spring & scroll inertia by dt seconds and emit OS events."""
        dt = max(1.0 / 500.0, min(0.05, dt))

        send_pos: Optional[tuple[float, float]] = None
        send_scroll_y = 0
        send_scroll_x = 0

        with self._lock:
            if self._initialized and self._active:
                err_x = self._target_x - self._pos_x
                err_y = self._target_y - self._pos_y
                speed = math.hypot(self._vel_x, self._vel_y)

                if math.hypot(err_x, err_y) < self.cfg.deadzone_norm and speed < 0.01:
                    self._vel_x = 0.0
                    self._vel_y = 0.0
                else:
                    # Analytical critically-damped spring integration (always stable!)
                    w = self.cfg.natural_freq
                    exp_term = math.exp(-w * dt)
                    # Position & velocity relative to target
                    dx0 = self._pos_x - self._target_x
                    dy0 = self._pos_y - self._target_y
                    c2x = self._vel_x + w * dx0
                    c2y = self._vel_y + w * dy0

                    self._pos_x = min(max(self._target_x + (dx0 + c2x * dt) * exp_term, 0.0), 1.0)
                    self._pos_y = min(max(self._target_y + (dy0 + c2y * dt) * exp_term, 0.0), 1.0)
                    self._vel_x = (self._vel_x - w * c2x * dt) * exp_term
                    self._vel_y = (self._vel_y - w * c2y * dt) * exp_term

                    if (
                        abs(self._pos_x - self._last_sent_x) > 1e-4
                        or abs(self._pos_y - self._last_sent_y) > 1e-4
                    ):
                        self._last_sent_x = self._pos_x
                        self._last_sent_y = self._pos_y
                        send_pos = (self._pos_x, self._pos_y)

            # Inertial scroll decay
            if abs(self._scroll_vy) > 1.0 or abs(self._scroll_vx) > 1.0:
                decay = math.exp(-self.cfg.scroll_friction * dt)
                avg_vy = self._scroll_vy * (1.0 - decay) / max(self.cfg.scroll_friction * dt, 1e-4)
                avg_vx = self._scroll_vx * (1.0 - decay) / max(self.cfg.scroll_friction * dt, 1e-4)
                self._scroll_acc_y += avg_vy * dt
                self._scroll_acc_x += avg_vx * dt
                self._scroll_vy *= decay
                self._scroll_vx *= decay

                if abs(self._scroll_acc_y) >= self.cfg.scroll_min_step:
                    send_scroll_y = int(self._scroll_acc_y)
                    self._scroll_acc_y -= send_scroll_y
                if abs(self._scroll_acc_x) >= self.cfg.scroll_min_step:
                    send_scroll_x = int(self._scroll_acc_x)
                    self._scroll_acc_x -= send_scroll_x
            else:
                self._scroll_vy = 0.0
                self._scroll_vx = 0.0

        if send_pos is not None:
            left, top, width, height = self.mouse.screen_bounds()
            sx = left + send_pos[0] * (width - 1)
            sy = top + send_pos[1] * (height - 1)
            self.mouse.move_to(sx, sy)

        if send_scroll_y != 0 or send_scroll_x != 0:
            self.mouse.scroll(dy=send_scroll_y, dx=send_scroll_x)

    def _run_loop(self) -> None:
        interval = 1.0 / max(30.0, self.cfg.tick_hz)
        prev_t = time.perf_counter()
        while self._running:
            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            self.step(dt)
            elapsed = time.perf_counter() - now
            sleep_time = interval - elapsed
            if sleep_time > 0.001:
                time.sleep(sleep_time)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
