"""Frame sources: Raspberry Pi camera (picamera2), USB camera and video files. All return BGR frames."""
import logging
import os
from pathlib import Path

import cv2

log = logging.getLogger(__name__)


class PiCamera:
    live = True

    def __init__(self, size: tuple[int, int], fps: float):
        from picamera2 import Picamera2  # system package on Raspberry Pi OS

        self._cam = Picamera2()
        # "RGB888" in picamera2 is BGR byte order in memory, i.e. what OpenCV expects.
        cfg = self._cam.create_video_configuration(main={"size": size, "format": "RGB888"},
                                                   controls={"FrameRate": fps})
        self._cam.configure(cfg)
        self._cam.start()
        self.fps = float(fps)
        log.info("Pi camera: %dx%d @ %.0f fps", *size, fps)

    def read(self):
        frame = self._cam.capture_array()
        return frame is not None, frame

    def close(self):
        self._cam.stop()
        self._cam.close()


class CvSource:
    def __init__(self, src, size: tuple[int, int] | None = None, fps: float | None = None):
        self.live = not isinstance(src, str) or src.startswith("/dev/video")
        self._cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if self.live else cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open input {src!r}")
        if self.live:
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if size:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            if fps:
                self._cap.set(cv2.CAP_PROP_FPS, fps)
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or fps or 30.0
        log.info("%s %s: %dx%d @ %.1f fps", "Camera" if self.live else "Video", src,
                 self._cap.get(cv2.CAP_PROP_FRAME_WIDTH), self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT), self.fps)

    def read(self):
        return self._cap.read()

    def close(self):
        self._cap.release()


def find_usb_camera() -> str | None:
    """First V4L2 capture node that sits on a USB bus (skips the Pi's CSI/ISP/codec nodes)."""
    for node in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])):
        if "/usb" in os.path.realpath(node / "device") and (node / "index").read_text().strip() == "0":
            return f"/dev/{node.name}"
    return None


def open_source(spec: str, size: tuple[int, int], fps: float):
    if spec == "rpi":
        return PiCamera(size, fps)
    if spec == "usb":
        dev = find_usb_camera()
        if dev is None:
            raise RuntimeError("No USB camera found (use --input rpi for the Pi camera module)")
        return CvSource(dev, size, fps)
    if spec.isdigit():
        return CvSource(f"/dev/video{spec}", size, fps)
    if not spec.startswith("/dev/") and not Path(spec).exists():
        raise RuntimeError(f"Input not found: {spec}")
    return CvSource(spec, size, fps)
