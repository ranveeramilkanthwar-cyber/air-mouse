# Real-Time Camera Air Mouse

Control your Windows mouse cursor and all mouse actions in real time using your webcam and hand gestures, powered by a **120 Hz critically-damped spring-damper physics engine**, **One-Euro adaptive smoothing**, **30+ FPS MSMF camera capture**, and OpenCV Zoo's MediaPipe ONNX hand models.

## Quick Start

```powershell
.venv\Scripts\python.exe air_mouse.py
```

Or double-click `run_air_mouse.bat`.

### Optional CLI Flags

- `--camera 0` — Choose camera index (default `0` for built-in laptop camera)
- `--preview-width 384` — Small floating preview width in pixels (default `384`, height scales automatically)
- `--no-topmost` — Disable always-on-top for the small preview window
- `--primary-only` — Constrain cursor to primary monitor (default maps full virtual desktop)
- `--no-mirror` — Disable horizontal mirror flip
- `--no-preview` — Run headless without the preview window

## Hand Gestures (Two-Hand Whole-Palm Controls Only)

| Hand & Palm Pose | Mouse Action |
| --- | --- |
| **Right Hand — Closed Palm** | Move cursor smoothly (120 Hz spring physics, palm center tracking) |
| **Right Hand — Open Palm (still)** | Stop / Hold cursor movement |
| **Right Hand — Open Palm (move Up / Down)** | Smooth inertial **Scroll Up / Down** |
| **Left Hand — Open Palm (quick show)** | **Left Click** (two quick shows = OS Double Click) |
| **Left Hand — Open Palm (hold + move Right Hand)** | **Left Click & Drag** (lower/close Left Hand to Drop) |
| **Left Hand — Closed Palm** | **Right Click** (fires once per closed palm show) |

## Preview Window Hotkeys

- `Space` or `P`: Pause / Resume gesture control
- `+` / `-`: Increase / Decrease pointer sensitivity (adjusts active control box)
- `M`: Toggle camera horizontal mirror
- `C`: Cycle camera index
- `S`: Toggle small (`384x216`) / normal (`640x360`) preview window size
- `T`: Toggle always-on-top preview window
- `H`: Toggle HUD & hand skeleton overlay
- `Q` or `Esc`: Quit cleanly (safely releases any held mouse buttons)
