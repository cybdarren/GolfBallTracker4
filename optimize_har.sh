#!/usr/bin/env bash
# Quantize (optimize) the golf-ball YOLOv8n ONNX for Hailo-10H into an optimized HAR, at a chosen
# optimization level. Levels 1+ need a GPU in practice, so this is what the Colab notebook
# (notebooks/dfc_optimize_colab.ipynb) runs; then compile the HAR on the laptop:
#     HAR=models/golf_ball_yolov8n_opt2.har ./compile_hef.sh
#
#   Usage: ./optimize_har.sh ONNX OUT.har [CALIB_DIR]
#   Env:   OPT_LEVEL     0-4 (default 2). 0 = what the laptop's CPU-only compile did.
#          COMPRESSION   0-5 (default 0: keep all weights 8-bit; >0 moves some to 4-bit)
#          DFC_BIN       bin dir of the DFC venv (default ~/hailo_dfc/bin)
# The plain laptop path (./compile_hef.sh, which optimizes and compiles in one go) is unchanged.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ONNX="$(realpath "${1:?Usage: $0 ONNX OUT.har [CALIB_DIR]}")"
OUT="$(realpath -m "${2:?Usage: $0 ONNX OUT.har [CALIB_DIR]}")"
CALIB="$(realpath "${3:-$HERE/datasets/golf_ball/train/images}")"
OPT_LEVEL="${OPT_LEVEL:-2}"
COMPRESSION="${COMPRESSION:-0}"
DFC_BIN="${DFC_BIN:-$HOME/hailo_dfc/bin}"
export PATH="$DFC_BIN:$PATH"   # hailomz, and onnxsim for the DFC

[[ -f "$ONNX" ]] || { echo "No ONNX at $ONNX" >&2; exit 1; }
n_calib=$(find "$CALIB" -maxdepth 1 -type f | wc -l)
echo "ONNX $ONNX | calibration images: $n_calib in $CALIB | optimization_level=$OPT_LEVEL compression_level=$COMPRESSION"
(( OPT_LEVEL < 2 || n_calib >= 1024 )) || echo "warning: levels 2+ fine-tune on 1024 images; only $n_calib available" >&2

# The Model Zoo's yolov8n model script, plus an explicit optimization flavor. Its NMS config path is
# relative to the script's own folder, so make it absolute for a script living elsewhere.
# -I: ignore the current directory, where a hailo_model_zoo source checkout would shadow the package.
ALLS_DIR="$("$DFC_BIN/python" -I -c 'import hailo_model_zoo, os; print(os.path.join(os.path.dirname(hailo_model_zoo.__file__), "cfg/alls/generic"))')"
[[ -f "$ALLS_DIR/yolov8n.alls" ]] || { echo "Model Zoo yolov8n.alls not found (in '$ALLS_DIR')" >&2; exit 1; }
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
sed "s#\"\.\./\.\./postprocess_config/#\"$(realpath "$ALLS_DIR/../../postprocess_config")/#" "$ALLS_DIR/yolov8n.alls" > "$WORK/model.alls"
echo "model_optimization_flavor(optimization_level=$OPT_LEVEL, compression_level=$COMPRESSION)" >> "$WORK/model.alls"
echo "--- model script"; cat "$WORK/model.alls"; echo "---"

cd "$WORK"
hailomz optimize yolov8n \
    --ckpt "$ONNX" \
    --hw-arch hailo10h \
    --calib-path "$CALIB" \
    --classes 1 \
    --model-script "$WORK/model.alls" \
    --end-node-names \
        /model.22/cv2.0/cv2.0.2/Conv /model.22/cv3.0/cv3.0.2/Conv \
        /model.22/cv2.1/cv2.1.2/Conv /model.22/cv3.1/cv3.1.2/Conv \
        /model.22/cv2.2/cv2.2.2/Conv /model.22/cv3.2/cv3.2.2/Conv
mkdir -p "$(dirname "$OUT")"
mv -f yolov8n.har "$OUT"
echo "Optimized HAR: $OUT"
