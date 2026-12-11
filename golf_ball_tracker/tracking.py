"""Motion-predicted multi-ball tracker.

ByteTrack-style IoU matching loses small, fast objects: a ball in flight usually moves more than its
own diameter between frames, so consecutive boxes don't overlap. BallTracker instead predicts each
ball's next centre from its velocity and matches detections by centre distance, gated by ball size.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BallTrack:
    track_id: int
    center: np.ndarray            # last measured centre (x, y)
    size: float                   # mean box side in px
    score: float
    tlbr: tuple
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))  # px / frame
    hits: int = 1
    missed: int = 0

    def predict(self, max_coast: int) -> np.ndarray:
        # Extrapolate a lost ball only a few frames; beyond that, stay at the last estimate.
        return self.center + self.velocity * min(self.missed + 1, max_coast)

    def take(self, center, size, score, tlbr, alpha: float) -> None:
        step = (center - self.center) / (self.missed + 1)
        self.velocity = step if self.hits == 1 else alpha * step + (1 - alpha) * self.velocity
        self.center = np.asarray(center, np.float32)
        self.size, self.score, self.tlbr = float(size), float(score), tuple(tlbr)
        self.hits += 1
        self.missed = 0


class BallTracker:
    """Constant-velocity, greedy nearest-neighbour tracker for a handful of small fast objects.

    - Two thresholds: any detection >= the extraction threshold (config score_thres) can extend
      a track, but only detections >= new_track_thresh can start one. Flickery balls keep their ID.
    - Unmatched detections within dup_radius ball-sizes of a live track are duplicates, not balls.
    - Stationary balls (speed < static_speed_px/frame) survive max_missed_static missed frames;
      moving ones only max_missed.
    """

    def __init__(self, max_missed: int = 10, max_missed_static: int = 90, static_speed_px: float = 2.0,
                 min_hits: int = 2, new_track_thresh: float = 0.35, dup_radius: float = 1.0,
                 gate_scale: float = 4.0, gate_min_px: float = 40.0, max_coast: int = 5,
                 velocity_smoothing: float = 0.6):
        self.max_missed = max_missed
        self.max_missed_static = max_missed_static
        self.static_speed_px = static_speed_px
        self.min_hits = min_hits
        self.new_track_thresh = new_track_thresh
        self.dup_radius = dup_radius
        self.gate_scale = gate_scale
        self.gate_min_px = gate_min_px
        self.max_coast = max_coast
        self.alpha = velocity_smoothing
        self.tracks: list[BallTrack] = []
        self._next_id = 1

    def _is_static(self, t: BallTrack) -> bool:
        return t.hits >= 3 and float(np.linalg.norm(t.velocity)) < self.static_speed_px

    def update(self, dets: np.ndarray) -> list[BallTrack]:
        """dets: Nx5 [x1, y1, x2, y2, score]. Returns confirmed tracks measured this frame."""
        n = len(dets)
        centers = np.stack([(dets[:, 0] + dets[:, 2]) / 2, (dets[:, 1] + dets[:, 3]) / 2], 1) if n else np.empty((0, 2))
        sizes = ((dets[:, 2] - dets[:, 0]) + (dets[:, 3] - dets[:, 1])) / 2 if n else np.empty(0)

        # Greedy matching: closest pairs first; on near-ties the older track (more hits) wins.
        pairs = []
        for ti, t in enumerate(self.tracks):
            pred = t.predict(self.max_coast)
            gate = max(self.gate_min_px, self.gate_scale * t.size) * (1 + 0.5 * min(t.missed, self.max_coast))
            for di in range(n):
                d = float(np.linalg.norm(centers[di] - pred))
                if d <= gate:
                    pairs.append((round(d / max(t.size * 0.25, 1.0)), -t.hits, d, ti, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for *_, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.tracks[ti].take(centers[di], sizes[di], dets[di, 4], dets[di, :4], self.alpha)

        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
        self.tracks = [t for t in self.tracks
                       if t.missed <= (self.max_missed_static if self._is_static(t) else self.max_missed)]

        # New tracks: confident, unmatched, and not a duplicate box on an existing ball.
        for di in range(n):
            if di in used_d or dets[di, 4] < self.new_track_thresh:
                continue
            if any(np.linalg.norm(centers[di] - t.center) < self.dup_radius * max(t.size, sizes[di])
                   for t in self.tracks):
                continue
            self.tracks.append(BallTrack(self._next_id, centers[di].astype(np.float32),
                                         float(sizes[di]), float(dets[di, 4]), tuple(dets[di, :4])))
            self._next_id += 1

        self._merge_duplicates()
        return [t for t in self.tracks if t.missed == 0 and t.hits >= self.min_hits]

    def _merge_duplicates(self) -> None:
        """If two tracks sit on the same ball, keep the older ID (taking the fresher measurement)."""
        self.tracks.sort(key=lambda t: -t.hits)
        keep: list[BallTrack] = []
        for t in self.tracks:
            older = next((k for k in keep
                          if np.linalg.norm(t.center - k.center) < self.dup_radius * max(t.size, k.size)), None)
            if older is None:
                keep.append(t)
            elif t.missed < older.missed:
                older.center, older.size, older.score, older.tlbr = t.center, t.size, t.score, t.tlbr
                older.missed = t.missed
        self.tracks = keep
