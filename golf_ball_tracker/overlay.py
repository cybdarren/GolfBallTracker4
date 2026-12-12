"""Per-frame annotation: run the tracker, draw boxes, trajectory trails, speed, ball count, FPS and
the zoom panel."""
import colorsys
import time
from collections import deque

import cv2
import numpy as np

from golf_ball_tracker.tracking import BallTracker
from golf_ball_tracker.zoom import ZoomPanel

FONT = cv2.FONT_HERSHEY_SIMPLEX


class GolfBallAnnotator:
    """Stateful per-frame handler: detections (Nx5 pixel [x1, y1, x2, y2, score]) -> annotated frame."""

    def __init__(self, overlay_cfg: dict, tracker: BallTracker, source_fps: float | None,
                 trail_length: int | None = None, show_speed: bool = True, zoom_cfg: dict | None = None):
        self.tracker = tracker
        self.zoom = ZoomPanel(zoom_cfg) if zoom_cfg and zoom_cfg.get("enabled", True) else None
        self.fps = source_fps if source_fps and source_fps > 0 else 30.0
        self.trail_length = trail_length or overlay_cfg.get("trail_length", 40)
        self.linger_frames = overlay_cfg.get("trail_linger_frames", 45)
        self.show_speed = show_speed
        self.frame_idx = 0
        self.trails: dict[int, deque] = {}    # track_id -> deque[(frame_idx, (x, y))]
        self.seen_ids: set[int] = set()
        self._last_t: float | None = None
        self.display_fps = 0.0                # smoothed processed-frames-per-second

    def __call__(self, frame: np.ndarray, dets: np.ndarray) -> np.ndarray:
        self.frame_idx += 1
        tracks = self.tracker.update(dets)
        # Crop the zoom tiles before anything is drawn on the frame.
        panel = self.zoom.render(frame, tracks, track_color, put_text) if self.zoom else None

        for t in tracks:
            x1, y1, x2, y2 = map(int, t.tlbr)
            self.seen_ids.add(t.track_id)
            trail = self.trails.setdefault(t.track_id, deque(maxlen=self.trail_length))
            trail.append((self.frame_idx, (int(t.center[0]), int(t.center[1]))))

            color = track_color(t.track_id)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"#{t.track_id} {t.score * 100:.0f}%"
            speed = self.speed(trail)
            if self.show_speed and speed is not None:
                label += f"  {speed:.0f}px/s"
            put_text(frame, label, (x1, max(15, y1 - 6)))

        self._draw_trails(frame)
        self._update_fps()
        put_text(frame, f"Balls in view: {len(tracks)}   Tracked total: {len(self.seen_ids)}", (10, 25), 0.7)
        fps_text = f"FPS: {self.display_fps:.1f}"
        (tw, _), _ = cv2.getTextSize(fps_text, FONT, 0.7, 1)
        put_text(frame, fps_text, (frame.shape[1] - tw - 10, 25), 0.7)
        return frame if panel is None else np.hstack((frame, panel))

    def speed(self, trail: deque) -> float | None:
        """Centroid speed in pixels/second over the last few measured points."""
        pts = list(trail)[-5:]
        if len(pts) < 2:
            return None
        frames = pts[-1][0] - pts[0][0]
        dist = sum(np.hypot(b[1][0] - a[1][0], b[1][1] - a[1][1]) for a, b in zip(pts, pts[1:]))
        return float(dist / frames * self.fps) if frames else None

    def _update_fps(self) -> None:
        now = time.monotonic()
        if self._last_t is not None and now > self._last_t:
            inst = 1.0 / (now - self._last_t)
            self.display_fps = inst if self.display_fps == 0 else 0.9 * self.display_fps + 0.1 * inst
        self._last_t = now

    def _draw_trails(self, frame: np.ndarray) -> None:
        # Keep a lost ball's path on screen for a while so the shot shape stays visible.
        for tid in [tid for tid, tr in self.trails.items() if self.frame_idx - tr[-1][0] > self.linger_frames]:
            del self.trails[tid]
        for tid, trail in self.trails.items():
            color = track_color(tid)
            pts = [p for _, p in trail]
            for i in range(1, len(pts)):
                thickness = 1 + int(4 * i / len(pts))  # thicker toward the newest point
                cv2.line(frame, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)
            cv2.circle(frame, pts[-1], 4, color, -1, cv2.LINE_AA)


def track_color(track_id: int) -> tuple:
    """Distinct, stable, bright colour per ID (golden-ratio hue walk)."""
    r, g, b = colorsys.hsv_to_rgb((track_id * 0.618033988749895) % 1.0, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)   # BGR


_OUTLINE_OFFSETS = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def put_text(img, text, org, scale=0.5):
    """White text with a 1 px black outline.

    The outline is the same-weight text stamped at 8 neighbouring offsets. A thicker black copy
    underneath would drift: OpenCV 5 widens character spacing with thickness, so the shadow ends up
    increasingly displaced along longer strings.
    """
    x, y = org
    for dx, dy in _OUTLINE_OFFSETS:
        cv2.putText(img, text, (x + dx, y + dy), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)
