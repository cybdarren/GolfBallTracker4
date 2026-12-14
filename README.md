# GolfBallTracker4

Real-time golf ball detection and tracking on a **Raspberry Pi 5 + Hailo-10H** (AI HAT+ 2).
A custom single-class YOLOv8n runs on the Hailo-10H, with NMS done by HailoRT. A motion-predicted
tracker gives every ball a stable ID, a fading trajectory trail and a live speed readout.

- Runs at ~30 FPS (camera-limited) with the Pi Camera Module 3, a USB camera or a video file
- Needs only HailoRT, `picamera2` and OpenCV on the Pi; no other Hailo SDKs or app frameworks
- Includes everything to retrain the model, recompile it for the Hailo-10H and deploy it with one command

## How it works

```
camera ─► capture thread ─► letterbox 640×640 RGB ─► Hailo-10H YOLOv8n + HailoRT NMS (async)
                                                          │
display/save ◄─ overlay (boxes, trails, px/s, FPS, zoom tiles) ◄─ BallTracker ◄─ decode boxes
```

**Why a custom tracker?** IoU-based trackers such as ByteTrack match boxes by overlap. A ball in
flight moves more than its own diameter per frame, so its boxes never overlap and the track is lost
immediately. `BallTracker` (`golf_ball_tracker/tracking.py`):

- predicts each ball's next centre with a smoothed constant-velocity model and matches by distance,
  gated by ball size;
- uses **two thresholds**: a detection ≥ 0.2 can continue a ball, but only ≥ 0.35 can start one,
  so balls near the confidence threshold don't flicker or change ID;
- **suppresses duplicate boxes**: a second box on a known ball never becomes a new ball, and
  overlapping tracks merge into the older ID;
- keeps a **still ball's ID for 3 s** without detections, but a moving one only for 10 frames
  (coasting along its velocity), so a ball in flight can't latch onto something unrelated.

## Repository layout

| Path | What |
|---|---|
| `golf_ball_tracker/` | The app: `app.py` (CLI + pipeline), `hailo_detector.py` (HailoRT async API), `sources.py` (Pi camera / USB / video), `tracking.py`, `overlay.py`, `zoom.py`, `config.json` |
| `models/golf_ball_yolov8n.pt` | Trained weights, dataset v3 (val mAP50 0.947, mAP50-95 0.750, P 0.921, R 0.920) |
| `models/golf_ball_yolov8n.hef` | The same model compiled for Hailo-10H (DFC 5.5.0, optimization level 0, needs HailoRT 5.5.x) |
| `deploy.sh` | One-command deploy from the dev machine to the Pi over SSH |
| `prepare_dataset.py`, `compile_hef.sh` | Retraining and recompiling the model |
| `notebooks/train_colab.ipynb` | Training on a Google Colab T4 GPU |
| `optimize_har.sh`, `notebooks/dfc_optimize_colab.ipynb` | GPU quantization (optimization level 2) on Google Colab |
| `evaluate.py` | Scores a `.pt`, or a HAR in the Hailo emulator, on a dataset split |
| `tests/` | Tracker and decoding tests (no Hailo hardware needed), including 15 s of real detections recorded on the Pi |
| `run.sh` | Launcher used on the Pi |
| `systemd/golf-ball-tracker4.service` | User service that starts the tracker on the Pi's desktop at boot |

## Hardware and software

- Raspberry Pi 5, Raspberry Pi OS (64-bit, Debian 13 "trixie"), Hailo-10H (AI HAT+ 2)
- HailoRT **5.5.0** runtime + PCIe driver on the Pi, plus its Python wheel
  `hailort-5.5.0-cp313-cp313-linux_aarch64.whl` (Hailo Developer Zone, login required)
- Camera: Pi Camera Module 3 (tested), any UVC USB camera, or a video file
- Dev machine (for deploy/compile): Linux or WSL2 on x86-64

## Deploy to the Pi

From the dev machine, with SSH key access to the Pi:

```bash
./deploy.sh pi@<pi-address>                       # copy, set up venv, test, start at boot
./deploy.sh pi@<pi-address> --run                 # ...and run it from this terminal too
./deploy.sh pi@<pi-address> --no-service          # deploy without (or remove) the boot service
./deploy.sh pi@<pi-address> --run -- --input rpi --fps 60 --resolution 1536x864
```

`deploy.sh` checks the Pi (aarch64, HailoRT 5.x, Hailo-10H detected), copies the app and HEF to
`~/GolfBallTracker4`, and creates a venv there (with system site-packages, so `picamera2` is
visible). It installs the HailoRT wheel and OpenCV into that venv, runs one inference on the device
as a smoke test, installs a `~/run_golf_ball_tracker` launcher, and installs and starts the
`golf-ball-tracker4` user service so the tracker appears on the Pi's desktop at every boot. It
never needs sudo. The first
time, put the HailoRT wheel next to this repo, in your Windows Downloads folder (WSL), or pass
`--pyhailort FILE`.

## Run (on the Pi)

After a deploy the tracker runs as a systemd user service, started with the desktop at boot:

```bash
systemctl --user status golf-ball-tracker4       # stop | start | restart | disable
journalctl --user-unit golf-ball-tracker4 -f     # logs
systemctl --user edit golf-ball-tracker4         # change its options, e.g.
#   [Service]
#   Environment="GBT_ARGS=--input rpi --fps 60"
```

Only one program can open the camera, so stop the service before running the tracker by hand:

```bash
~/run_golf_ball_tracker --input rpi                       # Pi camera, window on the Pi's display
~/run_golf_ball_tracker --input usb                       # first USB camera
~/run_golf_ball_tracker --input swing.mp4 --save out.avi  # video file, save annotated output
~/run_golf_ball_tracker --input rpi --no-display --time 15 --save /tmp/test.avi
```

| Option | Default | |
|---|---|---|
| `--input` | `rpi` | `rpi`, `usb`, a `/dev/videoN` index, or a video file |
| `--resolution`, `--fps` | `800x600`, `30` | Camera mode. The Camera Module 3 does 1536x864 at up to 120 fps, which reduces motion blur on real swings |
| `--hef`, `--config` | bundled | Model and tuning file |
| `--trail-length`, `--no-speed` | 40, off | Overlay |
| `--no-display`, `--save FILE`, `--time SEC` | | Headless, recording, timed runs |

Press `q` or Esc in the window to quit (the service then stays stopped until the next boot or
`systemctl --user start`).

### Tuning (`golf_ball_tracker/config.json`)

| Key | Default | Effect |
|---|---|---|
| `detection.score_thres` | 0.2 | Lowest score that can *continue* a ball |
| `tracker.new_track_thresh` | 0.35 | Score needed to *start* a new ball |
| `tracker.max_missed` / `max_missed_static` | 10 / 90 | Frames a moving / still ball may go undetected before its ID is dropped |
| `tracker.static_speed_px` | 2.0 | Below this speed (px/frame) a ball counts as still |
| `tracker.dup_radius` | 1.0 | Boxes within this many ball widths of a known ball are duplicates |
| `tracker.gate_scale`, `gate_min_px` | 4.0, 40 | Matching radius; raise for very fast balls or low frame rates |
| `tracker.max_coast` | 5 | Frames a lost moving ball is extrapolated |
| `tracker.min_hits` | 2 | Detections before a ball is shown and counted |
| `overlay.trail_length`, `trail_linger_frames` | 40, 45 | Trail look |
| `zoom.enabled` | true | Column of zoom tiles to the right of the video (each tile is video height / 4 square) |
| `zoom.tiles` | 4 | Balls shown zoomed (1–4). A ball keeps its tile while tracked; free tiles go to the longest-tracked balls |
| `zoom.crop_scale`, `min_crop_px` | 3.0, 40 | Crop side = 3 × ball size, never under 40 px (caps the magnification) |
| `zoom.smoothing` | 0.6 | Steadies the zoomed view against detector jitter (0 = none) |
| `zoom.hold_frames` | 15 | Frames a ball that dropped out of view keeps its tile (shown with a grey border) |

## Retrain and recompile the model

Needs an x86-64 machine. The Hailo Dataflow Compiler doesn't run on the Pi.

```bash
python3 prepare_dataset.py "../Golf Balls.v3i.yolov8.zip" datasets/golf_ball_v3   # all labels -> 1 class
# (any Roboflow YOLOv8 export works; with no arguments it uses the original v1 export -> datasets/golf_ball)
yolo detect train data=datasets/golf_ball_v3/data.yaml model=yolov8n.pt imgsz=640 epochs=100 patience=25
CALIB_DIR=datasets/golf_ball_v3/train/images ./compile_hef.sh runs/detect/train/weights/best.pt   # -> models/golf_ball_yolov8n.hef
# or all in one on the laptop's CPU, then deploy:
#   ./deploy.sh pi@<pi-address> --retrain --dataset "../Golf Balls.v3i.yolov8.zip"
```

Toolchain used: ultralytics 8.4 (training/export) and Hailo DFC 5.5.0 with
[hailo_model_zoo](https://github.com/hailo-ai/hailo_model_zoo) v5.5.0 (`hailomz compile`).
`compile_hef.sh` cuts the ONNX graph at the six YOLOv8 head convolutions (`--end-node-names`).
With ultralytics ≥ 8.4 exports the Model Zoo's automatic end nodes fail with
*"expected conv but found activation"*.

The shipped model is v3, trained on Colab, quantized at optimization level 0. On the v3 test split
(171 images, 275 balls; `evaluate.py`, score ≥ 0.35) the 8-bit model in the DFC emulator matches the
float model: precision 0.870 vs 0.871, recall 0.829 vs 0.833, AP50 0.814 vs 0.811. GPU optimization
level 2 (Colab notebook below) lowered all scores, trading recall (0.764) for fewer false detections,
so level 0 is the better fit for the tracker. For comparison, the earlier v1 model on the same test
split: precision 0.776, recall 0.844, twice the false detections (67 vs 34).

`compile_hef.sh` options (environment variables): `CALIB_DIR=DIR` calibration images,
`SKIP_EXPORT=1` reuse the ONNX, `HEF_OUT=FILE` to build a trial model without touching the
shipped `models/golf_ball_yolov8n.*`, and `HAR=FILE` to compile an already-optimized HAR
(`PERFORMANCE=1` for a longer compiler search).

### Training on Google Colab

Training on the laptop's CPU takes about 6 hours; a free Colab T4 takes about 1–1.5. Put the dataset
zip in `MyDrive/GolfBallTracker4/` on Google Drive, open `notebooks/train_colab.ipynb` in Colab
(File → Open notebook → GitHub → this repo and branch), select a T4 runtime and run all cells.
It trains with the same settings as the laptop, saves each epoch to Drive (re-running resumes after a
disconnect), scores the new model against the shipped one on the test split, and saves
`MyDrive/GolfBallTracker4/golf_ball_yolov8n_v3.pt`. Compile that on the laptop
(`HEF_OUT=models/candidates/golf_ball_yolov8n_v3.hef ./compile_hef.sh <the .pt>`), or quantize
it on the GPU first as below.

### GPU optimization on Google Colab

Without a GPU the DFC quantizes at optimization level 0 (statistics only). Higher levels
(equalization and fine-tuning against the float model) need a GPU, so they run on a free Colab T4:

1. Put the dataset zip and `hailo_dataflow_compiler-5.5.0-py3-none-linux_x86_64.whl`
   (Hailo Developer Zone) in `MyDrive/GolfBallTracker4/` on Google Drive.
2. Open `notebooks/dfc_optimize_colab.ipynb` in Colab
   (File → Open notebook → GitHub → this repo and branch), select a T4 runtime, set `MODEL_PT`
   (empty = the shipped model, or a `.pt` in Drive such as the trained v3 model), run all cells.
   It installs the DFC in its own venv, runs `optimize_har.sh` at level 2 (and level 0 for
   comparison), scores both with `evaluate.py`, and saves the HARs to
   `MyDrive/GolfBallTracker4/dfc_runs/`.
3. On the laptop, compile the HAR and score it before shipping it:

```bash
HAR=models/candidates/golf_ball_yolov8n_opt2.har HEF_OUT=models/candidates/golf_ball_yolov8n_opt2.hef ./compile_hef.sh
~/hailo_dfc/bin/python evaluate.py --har models/candidates/golf_ball_yolov8n_opt2.har --data datasets/golf_ball_v3
# promote it: copy the HEF over models/golf_ball_yolov8n.hef, then ./deploy.sh as usual
```

`optimize_har.sh` also runs on the laptop (`OPT_LEVEL=0`, or slowly on CPU at higher levels).

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests
```

## Known limitations

- The v3 model finds small, distant balls that v1 missed, but a large, close ball on a busy
  background (e.g. a patterned blanket) can score only ~0.25: it is followed once found but may take
  a moment to appear. Adding labelled frames from your own camera setup and retraining is the
  biggest improvement available.
- Speed is in pixels/second. Real-world units need camera calibration or a known reference distance.

## Credits

- Training data: "Golf Balls" dataset on Roboflow Universe, licensed **CC BY 4.0**: v1 for the
  first model, and v3 (a cleaned, single-class revision of it) for the current one. The trained
  model in `models/` is derived from it.
- Model architecture and training: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Hailo-10H runtime and compiler: [Hailo](https://hailo.ai).

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0),
matching the license of Ultralytics YOLOv8, which was used to train the model in `models/`.
The training data remains under its own CC BY 4.0 license.
