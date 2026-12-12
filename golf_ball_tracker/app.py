"""Golf ball tracker: YOLOv8n golf-ball detector on a Hailo-10H with motion-predicted tracking.

Pipeline:  capture thread -> submit thread (HailoRT async) -> result queue -> main thread (track/draw/show)
Run:       python -m golf_ball_tracker --input rpi
"""
import argparse
import json
import logging
import queue
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import cv2

from golf_ball_tracker.overlay import GolfBallAnnotator
from golf_ball_tracker.tracking import BallTracker

PKG_DIR = Path(__file__).resolve().parent
DEFAULT_HEF = PKG_DIR.parent / "models" / "golf_ball_yolov8n.hef"
MAX_IN_FLIGHT = 6   # frames between capture and display; bounds latency and memory
log = logging.getLogger("golf_ball_tracker")


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="golf_ball_tracker", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", "-i", default="rpi",
                   help="rpi (Pi camera module), usb (first USB camera), a /dev/videoN index, or a video file")
    p.add_argument("--hef", default=str(DEFAULT_HEF), help="compiled model (default: %(default)s)")
    p.add_argument("--config", default=str(PKG_DIR / "config.json"), help="thresholds and tracker tuning")
    p.add_argument("--resolution", default="800x600", help="camera capture size WxH (default: %(default)s)")
    p.add_argument("--fps", type=float, default=30, help="camera frame rate (default: %(default)s)")
    p.add_argument("--trail-length", type=int, default=None, help="past positions drawn per ball")
    p.add_argument("--no-speed", action="store_true", help="hide per-ball speed (px/s)")
    p.add_argument("--no-display", action="store_true", help="run without a window")
    p.add_argument("--save", metavar="FILE", help="write the annotated video (e.g. out.avi)")
    p.add_argument("--time", type=float, metavar="SEC", help="stop after this many seconds")
    p.add_argument("--debug", action="store_true", help="verbose logging")
    return p.parse_args(argv)


def capture_loop(source, frames_q: queue.Queue, slots: threading.Semaphore, stop: threading.Event):
    try:
        while not stop.is_set():
            ok, frame = source.read()
            if not ok:
                break
            if source.live:
                # Live camera: never fall behind. Skip this frame if the pipeline is full.
                if not slots.acquire(blocking=False):
                    continue
            else:
                # Video file: process every frame, waiting for room.
                while not slots.acquire(timeout=0.1):
                    if stop.is_set():
                        return
            frames_q.put(frame)
    except Exception:
        log.exception("Capture failed")
    finally:
        frames_q.put(None)


def submit_loop(detector, frames_q: queue.Queue, results_q: queue.Queue):
    try:
        while (frame := frames_q.get()) is not None:
            detector.submit(frame, lambda dets, err, f=frame: results_q.put((f, dets, err)))
        detector.wait_all()
    except Exception:
        log.exception("Inference failed")
    finally:
        results_q.put(None)


WINDOW_NAME = "Golf Ball Tracker"


def screen_size():
    """Return (width, height) of the display, or None if it can't be found."""
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
    except Exception:
        pass
    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True, timeout=2).stdout
        m = re.search(r"current (\d+) x (\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return None


def center_window(name, w, h):
    size = screen_size()
    if size is None:
        log.debug("Screen size unknown; leaving window where the window manager put it")
        return
    sw, sh = size
    cv2.moveWindow(name, max(0, (sw - w) // 2), max(0, (sh - h) // 2))


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    from golf_ball_tracker.hailo_detector import HailoDetector   # needs HailoRT; imported late so --help works anywhere
    from golf_ball_tracker.sources import open_source

    cfg = json.loads(Path(args.config).read_text())
    width, height = (int(v) for v in args.resolution.lower().split("x"))

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())   # flag only; cleanup happens below

    detector = HailoDetector(args.hef, cfg["detection"]["score_thres"], cfg["detection"]["max_detections"])
    source = open_source(args.input, (width, height), args.fps)
    annotator = GolfBallAnnotator(cfg["overlay"], BallTracker(**cfg["tracker"]), source.fps,
                                  trail_length=args.trail_length, show_speed=not args.no_speed,
                                  zoom_cfg=cfg.get("zoom"))

    frames_q: queue.Queue = queue.Queue()
    results_q: queue.Queue = queue.Queue()
    slots = threading.Semaphore(MAX_IN_FLIGHT)
    threads = [threading.Thread(target=capture_loop, args=(source, frames_q, slots, stop), name="capture", daemon=True),
               threading.Thread(target=submit_loop, args=(detector, frames_q, results_q), name="infer", daemon=True)]
    for t in threads:
        t.start()

    writer = None
    deadline = time.monotonic() + args.time if args.time else None
    frames, t0 = 0, time.monotonic()
    try:
        while True:
            try:
                item = results_q.get(timeout=0.5)
            except queue.Empty:
                if not any(t.is_alive() for t in threads):
                    break
                continue
            if item is None:
                break
            frame, dets, err = item
            slots.release()
            if err is not None:
                log.error("Inference error: %s", err)
                continue
            if stop.is_set():
                continue   # draining
            out = annotator(frame, dets)
            frames += 1

            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"MJPG"), source.fps,
                                             (out.shape[1], out.shape[0]))
                writer.write(out)
            if not args.no_display:
                cv2.imshow(WINDOW_NAME, out)
                if frames == 1:
                    center_window(WINDOW_NAME, out.shape[1], out.shape[0])
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    stop.set()
            if deadline and time.monotonic() >= deadline:
                stop.set()
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
        detector.close()
        source.close()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.monotonic() - t0
    log.info("Processed %d frames in %.1f s (%.1f FPS). Unique balls tracked: %d",
             frames, elapsed, frames / elapsed if elapsed else 0, len(annotator.seen_ids))
    if args.save:
        log.info("Saved %s", args.save)
