#!/usr/bin/env bash
# Export trained YOLOv8n golf-ball weights to ONNX and compile to a Hailo-10H HEF.
#   Usage: ./compile_hef.sh [path/to/best.pt]
#   Env:   SKIP_EXPORT=1   reuse models/golf_ball_yolov8n.onnx
#          CALIB_DIR=DIR   calibration images (default datasets/golf_ball/train/images)
#          HAR=FILE        compile an already-optimized HAR (e.g. from the Colab GPU notebook) instead:
#                          no export or optimization, just compile -> models/golf_ball_yolov8n.hef
#          HEF_OUT=FILE    where to write the HEF (default models/golf_ball_yolov8n.hef, the one
#                          deploy.sh ships; use another name to try a model out first)
#          PERFORMANCE=1   (with HAR) let the compiler search longer for a faster layout
# Needs: ~/hailo_env (ultralytics) for export, ~/hailo_dfc (DFC 5.5.0 + hailo_model_zoo v5.5.0) for compile.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PT="${1:-$HERE/runs/golf_ball_v8n/weights/best.pt}"
OUT="$HERE/models"
CALIB="$(realpath -m "${CALIB_DIR:-$HERE/datasets/golf_ball/train/images}")"   # absolute: we cd below
mkdir -p "$OUT"

if [[ -n "${HAR:-}" ]]; then
    HAR="$(realpath "$HAR")"
    HEF_OUT="$(realpath -m "${HEF_OUT:-$OUT/golf_ball_yolov8n.hef}")"
    echo "Compiling optimized HAR $HAR for hailo10h${PERFORMANCE:+ (performance mode)}"
    mkdir -p "$(dirname "$HEF_OUT")" && cd "$(dirname "$HEF_OUT")"
    export PATH="$HOME/hailo_dfc/bin:$PATH"
    ~/hailo_dfc/bin/python - "$HAR" "$HEF_OUT" "${PERFORMANCE:-0}" <<'EOF'
import sys
from hailo_sdk_client import ClientRunner
har, hef_path, performance = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
runner = ClientRunner(har=har, hw_arch="hailo10h")
if performance:
    runner.load_model_script("performance_param(compiler_optimization_level=max)", append=True)
hef = runner.compile()
open(hef_path, "wb").write(hef)
EOF
    echo "HEF ready: $HEF_OUT"
    exit 0
fi

ONNX="$OUT/golf_ball_yolov8n.onnx"
if [[ "${SKIP_EXPORT:-0}" != 1 ]]; then
    echo "[1/2] Exporting $PT -> ONNX"
    ~/hailo_env/bin/yolo export model="$PT" format=onnx opset=11 imgsz=640 simplify=True
    if [[ -n "${HEF_OUT:-}" ]]; then
        ONNX="$(realpath "${PT%.pt}.onnx")"        # a trial model: leave the shipped model's files alone
    else
        [[ "$(realpath "${PT%.pt}.onnx")" == "$(realpath -m "$ONNX")" ]] || cp "${PT%.pt}.onnx" "$ONNX"
    fi
fi
HEF_OUT="$(realpath -m "${HEF_OUT:-$OUT/golf_ball_yolov8n.hef}")"

echo "[2/2] Compiling for hailo10h (1 class)"
mkdir -p "$(dirname "$HEF_OUT")" && cd "$(dirname "$HEF_OUT")"
export PATH="$HOME/hailo_dfc/bin:$PATH"   # so the DFC finds onnxsim
# Cut the graph at the 6 raw head convs (box: cv2.*, class: cv3.*); the yolov8n.alls
# script adds the sigmoid on-device and NMS in HailoRT (on the host CPU). Ultralytics 8.4's
# DFL/concat tail is dropped.
hailomz compile yolov8n \
    --ckpt "$ONNX" \
    --hw-arch hailo10h \
    --calib-path "$CALIB" \
    --classes 1 \
    --end-node-names \
        /model.22/cv2.0/cv2.0.2/Conv /model.22/cv3.0/cv3.0.2/Conv \
        /model.22/cv2.1/cv2.1.2/Conv /model.22/cv3.1/cv3.1.2/Conv \
        /model.22/cv2.2/cv2.2.2/Conv /model.22/cv3.2/cv3.2.2/Conv
mv -f yolov8n.hef "$HEF_OUT"
echo "HEF ready: $HEF_OUT"
