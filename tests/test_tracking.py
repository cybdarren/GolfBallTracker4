"""Tracker and decoding tests. No Hailo hardware needed: python -m pytest tests"""
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from golf_ball_tracker.overlay import GolfBallAnnotator  # noqa: E402
from golf_ball_tracker.tracking import BallTracker  # noqa: E402

CFG = json.loads((ROOT / "golf_ball_tracker" / "config.json").read_text())


def box(cx, cy, r=14, score=0.9):
    return [cx - r, cy - r, cx + r, cy + r, score]


def make_tracker():
    return BallTracker(**CFG["tracker"])


def test_fast_ball_keeps_id_through_flight_and_occlusion():
    """A 28 px ball moving ~20-40 px/frame (no box overlap between frames) and hidden for 10 frames."""
    tr = make_tracker()
    ids = set()
    for f in range(60):
        dets = [box(1100, 200, score=0.8)]                      # a second, static ball
        if f < 40 or f >= 50:
            dets.append(box(100 + f * 18, 600 - 30 * f + 0.55 * f * f))
        for t in tr.update(np.array(dets, np.float32)):
            ids.add(t.track_id)
    assert ids == {1, 2}


def test_duplicate_box_does_not_create_new_ball():
    """Regression: two overlapping boxes on one ball used to spawn a second track that stole the ID."""
    tr = make_tracker()
    for _ in range(20):
        tr.update(np.array([box(250, 238, score=0.42)], np.float32))
    for _ in range(20):
        tr.update(np.array([box(250, 238, score=0.40), box(251, 241, r=12, score=0.36)], np.float32))
    assert [t.track_id for t in tr.tracks] == [1]


def test_low_score_frames_continue_but_do_not_start_tracks():
    tr = make_tracker()
    assert tr.update(np.array([box(100, 100, score=0.25)], np.float32)) == []   # below new_track_thresh
    assert tr.tracks == []
    for _ in range(5):
        tr.update(np.array([box(100, 100, score=0.5)], np.float32))
    for _ in range(30):                                                          # flicker down to 0.25
        out = tr.update(np.array([box(100, 100, score=0.25)], np.float32))
    assert [t.track_id for t in out] == [1]


def test_static_ball_survives_long_dropout_moving_ball_does_not():
    tr = make_tracker()
    for _ in range(10):
        tr.update(np.array([box(300, 300)], np.float32))
    for _ in range(60):                       # 2 s at 30 fps with no detections
        tr.update(np.empty((0, 5), np.float32))
    assert tr.update(np.array([box(301, 300)], np.float32))[0].track_id == 1

    tr = make_tracker()
    for f in range(10):
        tr.update(np.array([box(100 + 20 * f, 300)], np.float32))
    for _ in range(CFG["tracker"]["max_missed"] + 1):
        tr.update(np.empty((0, 5), np.float32))
    assert tr.tracks == []


def test_replay_recorded_pi_scene_three_static_balls():
    """15 s of real detections from the Pi camera (3 still balls, one flickering around 0.35)."""
    rows = [json.loads(line) for line in (ROOT / "tests" / "data" / "pi_three_static_balls.jsonl").open()]
    tr, seen, visible = make_tracker(), set(), []
    for r in rows:
        d = np.array([x for x in r["d"] if x[4] >= CFG["detection"]["score_thres"]], np.float32).reshape(-1, 5)
        out = tr.update(d)
        seen |= {t.track_id for t in out}
        visible.append(len(out))
    assert seen == {1, 2, 3}
    assert sum(v == 3 for v in visible) >= 0.98 * len(visible)


def test_annotator_speed_and_frame_passthrough():
    ann = GolfBallAnnotator(CFG["overlay"], make_tracker(), source_fps=30)
    frame = np.zeros((720, 1280, 3), np.uint8)
    for f in range(10):
        out = ann(frame.copy(), np.array([box(100 + 10 * f, 300)], np.float32))
    assert out.shape == frame.shape
    (trail,) = ann.trails.values()
    assert abs(ann.speed(trail) - 300) < 1          # 10 px/frame at 30 fps


def test_letterbox_decode_roundtrip():
    """A box at known frame coordinates survives letterbox -> normalised model space -> decode."""
    sys.modules.setdefault("hailo_platform", types.SimpleNamespace(
        HEF=None, FormatType=None, HailoSchedulingAlgorithm=None, VDevice=None))
    from golf_ball_tracker.hailo_detector import decode_nms, letterbox

    frame = np.zeros((600, 800, 3), np.uint8)
    _, lb = letterbox(frame, 640, 640)
    x1, y1, x2, y2 = 200, 150, 260, 210
    to_norm = lambda v, pad: (v * lb.scale + pad) / 640  # noqa: E731
    raw = [np.array([[to_norm(y1, lb.pad_y), to_norm(x1, lb.pad_x), to_norm(y2, lb.pad_y), to_norm(x2, lb.pad_x), 0.9],
                     [0.1, 0.1, 0.2, 0.2, 0.05]], np.float32)]
    dets = decode_nms(raw, lb, 640, 640, 800, 600, score_thres=0.2, max_dets=20)
    assert dets.shape == (1, 5)
    np.testing.assert_allclose(dets[0, :4], [x1, y1, x2, y2], atol=0.5)
