"""Zoom panel: a column of square tiles beside the video, each a magnified view of one tracked ball."""
import cv2
import numpy as np

MAX_TILES = 4
EMPTY_BG = (32, 32, 32)


class _Slot:
    """One tile, bound to one ball ID until the ball has been out of view for hold_frames."""

    def __init__(self, track_id: int, center, side: float):
        self.track_id = track_id
        self.center = np.asarray(center, np.float32)
        self.side = float(side)
        self.last_seen = 0


class ZoomPanel:
    """Renders an (H x H/4) column of up to 4 square tiles, each tile H/4 pixels on a side.

    Balls keep their tile while tracked, so tiles don't swap around. A free tile goes to the
    longest-tracked ball that doesn't have one. A ball that drops out of view keeps its tile (showing
    its last position) for hold_frames, then the tile is released. Crop centre and size are smoothed
    so detector jitter isn't magnified.
    """

    def __init__(self, cfg: dict):
        self.tiles = int(np.clip(cfg.get("tiles", MAX_TILES), 1, MAX_TILES))
        self.crop_scale = float(cfg.get("crop_scale", 3.0))     # crop side = this x ball size
        self.min_crop_px = float(cfg.get("min_crop_px", 40))    # never magnify more than tile/min_crop
        self.smoothing = float(cfg.get("smoothing", 0.6))       # 0 = no smoothing, ->1 = very steady
        self.hold_frames = int(cfg.get("hold_frames", 15))
        self.slots: list[_Slot | None] = [None] * self.tiles
        self.frame_idx = 0

    def render(self, frame: np.ndarray, tracks: list, color_fn, text_fn) -> np.ndarray:
        """Crop from the clean frame (call before drawing on it) and return the panel image."""
        self.frame_idx += 1
        h = frame.shape[0]
        tile = h // MAX_TILES
        self._assign(tracks)

        panel = np.full((h, tile, 3), EMPTY_BG, np.uint8)
        for i, slot in enumerate(self.slots):
            y0 = i * tile
            view = panel[y0:y0 + tile]
            if slot is None:
                cv2.rectangle(view, (0, 0), (tile - 1, tile - 1), (70, 70, 70), 1)
                continue
            side = max(2, int(round(slot.side)))
            crop = _crop(frame, slot.center, side)
            interp = cv2.INTER_LINEAR if side < tile else cv2.INTER_AREA
            view[:] = cv2.resize(crop, (tile, tile), interpolation=interp)
            lost = slot.last_seen != self.frame_idx
            color = (128, 128, 128) if lost else color_fn(slot.track_id)
            cv2.rectangle(view, (1, 1), (tile - 2, tile - 2), color, 2)
            text_fn(view, f"#{slot.track_id}", (6, 18))
            text_fn(view, f"x{tile / side:.1f}", (6, tile - 8), 0.4)
        return panel

    def _assign(self, tracks: list) -> None:
        by_id = {t.track_id: t for t in tracks}
        a = 1.0 - self.smoothing
        for i, slot in enumerate(self.slots):
            if slot is None:
                continue
            t = by_id.get(slot.track_id)
            if t is not None:
                slot.center += a * (np.asarray(t.center, np.float32) - slot.center)
                slot.side += a * (self._side(t) - slot.side)
                slot.last_seen = self.frame_idx
            elif self.frame_idx - slot.last_seen > self.hold_frames:
                self.slots[i] = None

        taken = {s.track_id for s in self.slots if s is not None}
        waiting = sorted((t for t in tracks if t.track_id not in taken), key=lambda t: (-t.hits, t.track_id))
        for i in range(self.tiles):
            if self.slots[i] is None and waiting:
                t = waiting.pop(0)
                s = _Slot(t.track_id, t.center, self._side(t))
                s.last_seen = self.frame_idx
                self.slots[i] = s

    def _side(self, track) -> float:
        return max(self.min_crop_px, self.crop_scale * track.size)


def _crop(frame: np.ndarray, center, side: int) -> np.ndarray:
    """side x side crop centred on center; any part outside the frame is filled with EMPTY_BG."""
    h, w = frame.shape[:2]
    x0 = int(round(center[0] - side / 2))
    y0 = int(round(center[1] - side / 2))
    out = np.full((side, side, 3), EMPTY_BG, np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + side), min(h, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return out
