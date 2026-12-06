"""Unit tests for Two-Hand Whole-Palm GestureMouseEngine, OpenVINO GPU HandTracker, and PhysicsCursor."""

from __future__ import annotations

import ctypes
import time
import unittest

import numpy as np

from gesture_engine import GestureConfig, GestureMouseEngine
from hand_tracker import HandDetection, HandTracker
from mouse_controller import MouseController, _INPUT
from physics_cursor import PhysicsCursor


class FakeMouse:
    """Mock MouseController recording emitted mouse actions without moving the real cursor."""

    def __init__(self) -> None:
        self.left_down = False
        self.right_down = False
        self.middle_down = False
        self.moves: list[tuple[float, float]] = []
        self.left_clicks = 0
        self.double_clicks = 0
        self.right_clicks = 0
        self.middle_clicks = 0
        self.scrolls: list[tuple[int, int]] = []
        self.left_button_events: list[bool] = []

    def screen_bounds(self) -> tuple[int, int, int, int]:
        return 0, 0, 1920, 1080

    def move_to(self, x: float, y: float) -> tuple[int, int]:
        self.moves.append((x, y))
        return int(x), int(y)

    def set_left_button(self, pressed: bool) -> None:
        if pressed != self.left_down:
            self.left_down = pressed
            self.left_button_events.append(pressed)

    def left_click(self) -> None:
        self.left_clicks += 1

    def double_click(self) -> None:
        self.double_clicks += 1

    def right_click(self) -> None:
        self.right_clicks += 1

    def middle_click(self) -> None:
        self.middle_clicks += 1

    def scroll(self, dy: int = 0, dx: int = 0) -> None:
        self.scrolls.append((dy, dx))

    def release_all(self) -> None:
        if self.left_down:
            self.left_button_events.append(False)
        self.left_down = False
        self.right_down = False
        self.middle_down = False


def make_palm_hand(
    side: str = "right",
    open_palm: bool = False,
    center: tuple[float, float] = (320.0, 240.0),
    mirrored: bool = True,
) -> HandDetection:
    """Build synthetic 21-point Open or Closed Palm landmarks for Left or Right user hand."""
    cx, cy = center
    lm = np.zeros((21, 3), dtype=np.float32)

    lm[0] = [cx, cy + 100, 0]
    lm[1] = [cx - 35, cy + 75, 0]
    lm[2] = [cx - 55, cy + 45, 0]
    lm[3] = [cx - 65, cy + 20, 0]
    lm[4] = [cx - 75, cy - 5, 0]

    for idx, x in ((5, cx - 25), (9, cx), (13, cx + 25), (17, cx + 50)):
        lm[idx] = [x, cy, 0]
        if open_palm:
            lm[idx + 1] = [x, cy - 35, 0]
            lm[idx + 2] = [x, cy - 65, 0]
            lm[idx + 3] = [x, cy - 95, 0]
        else:
            lm[idx + 1] = [x, cy + 10, 0]
            lm[idx + 2] = [x, cy + 35, 0]
            lm[idx + 3] = [x, cy + 45, 0]

    wlm = np.zeros((21, 3), dtype=np.float32)
    wlm[:, :2] = (lm[:, :2] - lm[0, :2]) * 0.001

    handedness = (0.1 if mirrored else 0.9) if side == "right" else (0.9 if mirrored else 0.1)

    return HandDetection(
        bbox=np.array([cx - 90, cy - 110, cx + 90, cy + 120], dtype=np.float32),
        landmarks=lm,
        handedness=handedness,
        confidence=0.98,
        world_landmarks=wlm,
    )


class TestAirMouse(unittest.TestCase):
    def test_windows_sendinput_struct_size(self) -> None:
        ptr_size = ctypes.sizeof(ctypes.c_void_p)
        expected = 40 if ptr_size == 8 else 28
        self.assertEqual(ctypes.sizeof(_INPUT), expected)
        mc = MouseController()
        _, _, w, h = mc.screen_bounds()
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)

    def test_openvino_gpu_tracker_initializes(self) -> None:
        ht = HandTracker(prefer_gpu=True)
        self.assertTrue(ht.accelerator_label.startswith("OV:GPU"))
        self.assertEqual(ht.detect_hands(np.zeros((360, 640, 3), dtype=np.uint8), max_hands=2), [])

    def test_critically_damped_physics_no_overshoot(self) -> None:
        mouse = FakeMouse()
        phys = PhysicsCursor(mouse=mouse)
        phys.set_target(0.2, 0.2)
        phys.step(1.0 / 120.0)
        phys.set_target(0.8, 0.6)
        positions = []
        for _ in range(40):
            phys.step(1.0 / 120.0)
            positions.append(phys.current_pos())
        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]
        self.assertLessEqual(max(xs), 0.8001)
        self.assertLessEqual(max(ys), 0.6001)
        self.assertGreater(xs[-1], 0.78)
        self.assertGreater(ys[-1], 0.58)

    def test_right_closed_palm_moves_alone_and_open_palm_stops_or_scrolls(self) -> None:
        mouse = FakeMouse()
        engine = GestureMouseEngine(mouse=mouse)

        # Right Closed Palm alone moves cursor (never fires a click!)
        st1 = engine.update([make_palm_hand("right", open_palm=False, center=(360, 240))], 640, 480, mirrored=True)
        self.assertEqual(st1.mode, "MOVE")
        self.assertEqual(st1.right_label, "RIGHT: MOVE")
        engine.update([make_palm_hand("right", open_palm=False, center=(430, 240))], 640, 480, mirrored=True)
        moves_before_open = len(mouse.moves)
        self.assertGreater(moves_before_open, 0)

        # Right Open Palm held still stops cursor
        st_stop = engine.update([make_palm_hand("right", open_palm=True, center=(430, 240))], 640, 480, mirrored=True)
        self.assertEqual(st_stop.mode, "STOP")
        self.assertEqual(len(mouse.moves), moves_before_open)
        self.assertEqual(mouse.left_clicks, 0)
        self.assertEqual(mouse.right_clicks, 0)

        # Moving Right Open Palm up & down scrolls cleanly without moving cursor
        time.sleep(0.03)
        st_up = engine.update([make_palm_hand("right", open_palm=True, center=(430, 190))], 640, 480, mirrored=True)
        self.assertEqual(st_up.mode, "SCROLL")
        self.assertTrue(any(dy > 0 for dy, _ in mouse.scrolls))
        mouse.scrolls.clear()
        time.sleep(0.03)
        st_dn = engine.update([make_palm_hand("right", open_palm=True, center=(430, 250))], 640, 480, mirrored=True)
        self.assertEqual(st_dn.mode, "SCROLL")
        self.assertTrue(any(dy < 0 for dy, _ in mouse.scrolls))
        self.assertEqual(len(mouse.moves), moves_before_open)

    def test_left_open_palm_left_click_and_two_hand_drag(self) -> None:
        mouse = FakeMouse()
        engine = GestureMouseEngine(
            mouse=mouse,
            config=GestureConfig(left_open_confirm_sec=0.0, drag_hold_sec=0.10, cross_action_guard_sec=0.0),
        )

        r_hand = make_palm_hand("right", open_palm=False, center=(420, 240))
        l_open = make_palm_hand("left", open_palm=True, center=(180, 240))
        st = engine.update([r_hand, l_open], 640, 480, mirrored=True)
        self.assertEqual(st.mode, "LEFT CLICK")
        engine.update([r_hand], 640, 480, mirrored=True)
        engine.update([r_hand], 640, 480, mirrored=True)
        self.assertEqual(mouse.left_clicks, 1)
        self.assertEqual(mouse.left_button_events, [])

        engine.update([r_hand, l_open], 640, 480, mirrored=True)
        time.sleep(0.12)
        r_moved = make_palm_hand("right", open_palm=False, center=(490, 240))
        st_drag = engine.update([r_moved, l_open], 640, 480, mirrored=True)
        self.assertEqual(st_drag.mode, "DRAGGING")
        self.assertEqual(mouse.left_button_events, [True])

        engine.update([r_moved], 640, 480, mirrored=True)
        engine.update([r_moved], 640, 480, mirrored=True)
        self.assertEqual(mouse.left_button_events, [True, False])

    def test_left_closed_palm_right_click_and_anti_conflict_guard(self) -> None:
        mouse = FakeMouse()
        engine = GestureMouseEngine(
            mouse=mouse,
            config=GestureConfig(
                left_open_confirm_sec=0.0,
                left_closed_confirm_sec=0.02,
                right_click_cooldown_sec=0.0,
                cross_action_guard_sec=0.25,
            ),
        )

        # Closing Left Open Palm into Left Closed Palm after Left Click must NOT misfire Right Click
        l_open = make_palm_hand("left", open_palm=True, center=(180, 240))
        l_closed = make_palm_hand("left", open_palm=False, center=(180, 240))
        engine.update([l_open], 640, 480, mirrored=True)
        engine.update([l_closed], 640, 480, mirrored=True)
        time.sleep(0.03)
        engine.update([l_closed], 640, 480, mirrored=True)
        self.assertEqual(mouse.left_clicks, 1)
        self.assertEqual(mouse.right_clicks, 0)

        # Wait out guard, re-show Left Closed Palm -> single Right Click, no spam
        engine.update([], 640, 480, mirrored=True)
        time.sleep(0.26)
        engine.update([l_closed], 640, 480, mirrored=True)
        time.sleep(0.03)
        engine.update([l_closed], 640, 480, mirrored=True)
        self.assertEqual(mouse.right_clicks, 1)
        engine.update([l_closed], 640, 480, mirrored=True)
        self.assertEqual(mouse.right_clicks, 1)

    def test_mirrored_handedness_and_tiebreak(self) -> None:
        self.assertTrue(GestureMouseEngine._is_user_right_hand(make_palm_hand("right", mirrored=True), mirrored=True))
        self.assertFalse(GestureMouseEngine._is_user_right_hand(make_palm_hand("left", mirrored=True), mirrored=True))
        h_left_side = make_palm_hand("right", center=(160, 240), mirrored=True)
        h_right_side = make_palm_hand("right", center=(480, 240), mirrored=True)
        r_det, l_det = GestureMouseEngine._assign_hands([h_left_side, h_right_side], mirrored=True)
        self.assertIs(r_det, h_right_side)
        self.assertIs(l_det, h_left_side)

    def test_no_fluctuation_under_landmark_jitter(self) -> None:
        mouse = FakeMouse()
        engine = GestureMouseEngine(mouse=mouse)

        rng = np.random.default_rng(42)
        engine.update([make_palm_hand("right", open_palm=False, center=(360, 240))], 640, 480, mirrored=True)
        settled_moves = len(mouse.moves)

        for _ in range(15):
            noisy = make_palm_hand("right", open_palm=False, center=(360, 240))
            jitter_xy = rng.normal(0.0, 0.8, size=(21, 2)).astype(np.float32)
            noisy.landmarks[:, :2] += jitter_xy
            noisy.world_landmarks[:, :2] += jitter_xy * 0.001
            st = engine.update([noisy], 640, 480, mirrored=True)
            self.assertEqual(st.mode, "MOVE")
            time.sleep(0.025)

        self.assertLessEqual(len(mouse.moves) - settled_moves, 3)


if __name__ == "__main__":
    unittest.main()
