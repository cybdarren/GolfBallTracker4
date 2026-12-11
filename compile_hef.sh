#!/usr/bin/env bash
# Export trained YOLOv8n golf-ball weights to ONNX and compile to a Hailo-10H HEF.
#   Usage: ./compile_hef.sh [path/to/best.pt]
# Needs: ~/hailo_env (ultralytics) for export, ~/hailo_dfc (DFC 5.5.0 + hailo_model_zoo v5.5.0) for compile.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PT="${1:-$HERE/runs/golf_ball_v8n/weights/best.pt}"
OUT="$HERE/models"
CALIB="$HERE/datasets/golf_ball/train/images"
mkdir -p "$OUT"

if [[ "${SKIP_EXPORT:-0}" != 1 ]]; then
    echo "[1/2] Exporting $PT -> ONNX"
    ~/hailo_env/bin/yolo export model="$PT" format=onnx opset=11 imgsz=640 simplify=True
    [[ "$(realpath "${PT%.pt}.onnx")" == "$(realpath -m "$OUT/golf_ball_yolov8n.onnx")" ]] \
        || cp "${PT%.pt}.onnx" "$OUT/golf_ball_yolov8n.onnx"
fi

echo "[2/2] Compiling for hailo10h (1 class)"
cd "$OUT"
export PATH="$HOME/hailo_dfc/bin:$PATH"   # so the DFC finds onnxsim
# Cut the graph at the 6 raw head convs (box: cv2.*, class: cv3.*); the yolov8n.alls
# script adds the sigmoid + NMS on-device. Ultralytics 8.4's DFL/concat tail is dropped.
hailomz compile yolov8n \
    --ckpt "$OUT/golf_ball_yolov8n.onnx" \
    --hw-arch hailo10h \
    --calib-path "$CALIB" \
    --classes 1 \
    --end-node-names \
        /model.22/cv2.0/cv2.0.2/Conv /model.22/cv3.0/cv3.0.2/Conv \
        /model.22/cv2.1/cv2.1.2/Conv /model.22/cv3.1/cv3.1.2/Conv \
        /model.22/cv2.2/cv2.2.2/Conv /model.22/cv3.2/cv3.2.2/Conv
mv -f yolov8n.hef golf_ball_yolov8n.hef
echo "HEF ready: $OUT/golf_ball_yolov8n.hef"
