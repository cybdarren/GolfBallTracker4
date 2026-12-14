#!/usr/bin/env bash
# One-command deploy of the golf ball tracker to a Raspberry Pi 5 with a Hailo-10H, over SSH.
#
#   ./deploy.sh <user@pi-host> [--compile] [--retrain [--dataset ZIP]] [--pyhailort WHL] [--no-service] [--run [-- APP ARGS...]]
#
#   --retrain    train YOLOv8n again (hours on CPU), then export + compile
#   --dataset    Roboflow YOLOv8 export to train on (default ../Golf Balls.v1i.yolov8.zip)
#   --compile    rebuild the HEF from the existing ONNX before deploying. The Hailo Dataflow
#                Compiler is x86-only, so compiling happens here and the Pi gets the finished HEF.
#   --pyhailort  HailoRT Python wheel for the Pi (hailort-<ver>-cp313-cp313-linux_aarch64.whl from the
#                Hailo Developer Zone). Auto-found next to this repo or in Windows Downloads (WSL).
#                Only needed the first time, or after a HailoRT upgrade on the Pi.
#   --no-service don't install/enable the golf-ball-tracker4 user service (which starts the
#                tracker on the Pi's desktop at boot)
#   --run        run the tracker in this terminal afterwards (the service is paused meanwhile);
#                args after -- go to the app (default: --input rpi)
#
# Steps: local build (optional) -> check Pi (aarch64, HailoRT 5.x, Hailo-10H) -> copy app + HEF to
# ~/GolfBallTracker4 -> create/repair its venv (HailoRT wheel, OpenCV) -> on-device smoke test ->
# ~/run_golf_ball_tracker launcher -> boot-time user service. Needs no sudo on the Pi.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
HEF="$HERE/models/golf_ball_yolov8n.hef"
RDIR="GolfBallTracker4"            # on the Pi, relative to $HOME
LAUNCHER='~/run_golf_ball_tracker'
SERVICE=golf-ball-tracker4

HOST="" ; WHEEL="" ; DATASET_ZIP="$HERE/../Golf Balls.v1i.yolov8.zip" ; DATA_DIR="$HERE/datasets/golf_ball" ; DO_COMPILE=0 ; DO_RETRAIN=0 ; DO_RUN=0 ; DO_SERVICE=1 ; APP_ARGS=(--input rpi)
while [[ $# -gt 0 ]]; do
    case "$1" in
        --compile)   DO_COMPILE=1 ;;
        --retrain)   DO_RETRAIN=1 ; DO_COMPILE=1 ;;
        --pyhailort) WHEEL="$2" ; shift ;;
        --dataset)   DATASET_ZIP="$(realpath "$2")" ; shift
                     # datasets/golf_ball_v3 for "Golf Balls.v3i.yolov8.zip"; the v1 default keeps datasets/golf_ball
                     v=$(basename "$DATASET_ZIP" | grep -oE '\.v[0-9]+' | head -1 | tr -d .)
                     DATA_DIR="$HERE/datasets/golf_ball${v:+_$v}" ;;
        --run)       DO_RUN=1 ;;
        --no-service) DO_SERVICE=0 ;;
        --)          shift ; APP_ARGS=("$@") ; break ;;
        -h|--help)   sed -n '2,20p' "$0" ; exit 0 ;;
        -*)          echo "Unknown option $1" >&2 ; exit 2 ;;
        *)           HOST="$1" ;;
    esac
    shift
done
[[ -n "$HOST" ]] || { echo "Usage: $0 <user@pi-host> [--compile] [--retrain [--dataset ZIP]] [--pyhailort WHL] [--no-service] [--run [-- APP ARGS]]" >&2; exit 2; }

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
SSH_OPTS=(-o ConnectTimeout=10 -o ControlMaster=auto -o ControlPath="/tmp/gbt-deploy-%r@%h:%p" -o ControlPersist=60)
rsh()  { ssh "${SSH_OPTS[@]}" "$HOST" "$@"; }
RSYNC=(rsync -az -e "ssh ${SSH_OPTS[*]}")

# ------------------------------------------------------------------ 1. local build (optional)
if (( DO_RETRAIN )); then
    step "Retraining YOLOv8n (CPU, several hours)"
    [[ -d "$DATA_DIR" ]] || (cd "$HERE" && python3 prepare_dataset.py "$DATASET_ZIP" "$DATA_DIR")
    (cd "$HERE" && ~/hailo_env/bin/yolo detect train data="$DATA_DIR/data.yaml" model=yolov8n.pt \
        imgsz=640 epochs=100 batch=16 device=cpu patience=25 project="$HERE/runs" name=golf_ball_v8n exist_ok=True)
    cp "$HERE/runs/golf_ball_v8n/weights/best.pt" "$HERE/models/golf_ball_yolov8n.pt"
fi
if (( DO_COMPILE )); then
    step "Compiling HEF for hailo10h"
    if (( DO_RETRAIN )) || [[ ! -f "$HERE/models/golf_ball_yolov8n.onnx" ]]; then
        CALIB_DIR="$DATA_DIR/train/images" "$HERE/compile_hef.sh" "$HERE/models/golf_ball_yolov8n.pt"
    else
        SKIP_EXPORT=1 "$HERE/compile_hef.sh"
    fi
fi
[[ -f "$HEF" ]] || die "No HEF at $HEF (run with --compile)"
echo "HEF: $HEF ($(du -h "$HEF" | cut -f1), built $(date -r "$HEF" '+%F %T'))"

# ------------------------------------------------------------------ 2. target checks
step "Checking target $HOST"
RT_VER=$(rsh 'bash -s' <<'EOF'
set -e
[ "$(uname -m)" = aarch64 ] || { echo "expected aarch64 (64-bit Raspberry Pi OS)" >&2; exit 1; }
command -v hailortcli >/dev/null || { echo "HailoRT not installed on the Pi" >&2; exit 1; }
ver=$(hailortcli --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)
[ "${ver%%.*}" -ge 5 ] || { echo "HailoRT $ver found; 5.x is required for a Hailo-10H HEF" >&2; exit 1; }
hailortcli fw-control identify 2>/dev/null | grep -qi HAILO10H || { echo "No Hailo-10H device detected" >&2; exit 1; }
python3 -c 'import picamera2' 2>/dev/null || echo "warning: picamera2 not found; only USB cameras / video files will work" >&2
echo "$ver"
EOF
) || die "Target check failed (see above)"
echo "aarch64, Hailo-10H, HailoRT $RT_VER"

# ------------------------------------------------------------------ 3. copy app + model
# A running service holds the camera and the old code: stop it while we update.
if rsh "systemctl --user is-active -q $SERVICE" 2>/dev/null; then
    echo "Stopping the running $SERVICE service"
    rsh "systemctl --user stop $SERVICE"
fi
step "Copying app and model to ~/$RDIR"
rsh "mkdir -p $RDIR/models"
"${RSYNC[@]}" --delete --exclude '__pycache__' "$HERE/golf_ball_tracker/" "$HOST:$RDIR/golf_ball_tracker/"
"${RSYNC[@]}" "$HERE/run.sh" "$HERE/requirements.txt" "$HERE/README.md" "$HOST:$RDIR/"
"${RSYNC[@]}" "$HEF" "$HOST:$RDIR/models/"

# ------------------------------------------------------------------ 4. venv on the Pi
step "Preparing Python environment (~/$RDIR/.venv)"
rsh "[ -x $RDIR/.venv/bin/python ] || python3 -m venv --system-site-packages $RDIR/.venv"
PY="$RDIR/.venv/bin/python"
have_rt=$(rsh "$PY -c 'import importlib.metadata as m; print(m.version(\"hailort\"))' 2>/dev/null" || true)
if [[ "$have_rt" != "$RT_VER" ]]; then
    wheel_name="hailort-$RT_VER-cp313-cp313-linux_aarch64.whl"
    if ! rsh "test -f ~/$wheel_name"; then
        if [[ -z "$WHEEL" ]]; then
            WHEEL=$(ls -t "$HERE/$wheel_name" "$HERE/../$wheel_name" /mnt/c/Users/*/Downloads/"$wheel_name" 2>/dev/null | head -1 || true)
        fi
        [[ -n "$WHEEL" && -f "$WHEEL" ]] || die "The Pi needs the HailoRT $RT_VER Python wheel ($wheel_name).
Download it from the Hailo Developer Zone (HailoRT, Python 3.13, aarch64), then re-run (or pass --pyhailort FILE)."
        "${RSYNC[@]}" "$WHEEL" "$HOST:$wheel_name"
    fi
    echo "Installing $wheel_name${have_rt:+ (replacing $have_rt)}"
    rsh "$PY -m pip install -q --force-reinstall --no-deps ~/$wheel_name"
fi
rsh "$PY -c 'import cv2' 2>/dev/null" || { echo "Installing OpenCV"; rsh "$PY -m pip install -q -r $RDIR/requirements.txt"; }

# ------------------------------------------------------------------ 5. smoke test on the device
step "Smoke test: load the HEF on the Hailo-10H and run one inference"
rsh "cd $RDIR && .venv/bin/python -" <<'EOF' || die "Smoke test failed"
import threading, numpy as np
from golf_ball_tracker.app import DEFAULT_HEF
from golf_ball_tracker.hailo_detector import HailoDetector
det = HailoDetector(DEFAULT_HEF)
done, out = threading.Event(), {}
det.submit(np.zeros((600, 800, 3), np.uint8), lambda d, e: (out.update(d=d, e=e), done.set()))
ok = done.wait(10)
det.close()
if not ok or out.get("e") is not None:
    raise SystemExit(f"inference failed: {out.get('e', 'timeout')}")
print(f"inference OK ({det.in_w}x{det.in_h} input, {len(out['d'])} detections on a blank frame)")
EOF

# ------------------------------------------------------------------ 6. launcher
step "Installing $LAUNCHER"
# Never clobber something we didn't create (the marker line identifies our launcher).
rsh "[ ! -e $LAUNCHER ] || grep -qs 'installed by deploy.sh' $LAUNCHER" \
    || die "$LAUNCHER exists on the Pi and wasn't created by deploy.sh; move it and re-run"
rsh "cat > $LAUNCHER && chmod +x $LAUNCHER" <<EOF
#!/usr/bin/env bash
# Golf ball tracker launcher (installed by deploy.sh). Args pass through, e.g. --input rpi --fps 60
exec ~/$RDIR/run.sh "\$@"
EOF

# ------------------------------------------------------------------ 7. boot-time user service
UNIT_DIR='~/.config/systemd/user'
if (( DO_SERVICE )); then
    step "Installing the $SERVICE user service (starts the tracker on the desktop at boot)"
    rsh "mkdir -p $UNIT_DIR"
    "${RSYNC[@]}" "$HERE/systemd/$SERVICE.service" "$HOST:.config/systemd/user/"
    rsh "systemctl --user daemon-reload && systemctl --user enable -q $SERVICE"
    [[ "$(rsh "loginctl show-user \$USER -p Linger --value" 2>/dev/null)" == yes ]] \
        || echo "note: lingering is off, so the service starts when $HOST's desktop session logs in (autologin)"
elif rsh "test -f $UNIT_DIR/$SERVICE.service"; then
    step "Removing the $SERVICE user service (--no-service)"
    rsh "systemctl --user disable -q --now $SERVICE; rm -f $UNIT_DIR/$SERVICE.service; systemctl --user daemon-reload"
fi

if (( DO_RUN )); then
    step "Launching on $HOST: ${APP_ARGS[*]}  (q in the window or Ctrl-C here to stop)"
    ssh -t "${SSH_OPTS[@]}" "$HOST" "$LAUNCHER ${APP_ARGS[*]}" || true
fi
if (( DO_SERVICE )); then
    rsh "systemctl --user start $SERVICE"
    step "Deployed. The tracker is running on the Pi's screen and will start at every boot.
    Manage it on the Pi with:  systemctl --user stop|start|status $SERVICE
    Run it by hand (stop the service first, the camera can only be opened once):  $LAUNCHER --input rpi"
else
    step "Deployed. On the Pi run:  $LAUNCHER --input rpi"
fi
