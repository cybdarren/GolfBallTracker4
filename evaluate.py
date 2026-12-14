"""Score golf-ball models on a dataset split with one metric, whatever the model format.

    # an optimized HAR in the Hailo emulator (8-bit, and the float model it came from); DFC venv
    ~/hailo_dfc/bin/python evaluate.py --har models/golf_ball_yolov8n_opt2.har --data datasets/golf_ball_v3
    # trained PyTorch weights; ultralytics venv
    ~/hailo_env/bin/python evaluate.py --pt models/golf_ball_yolov8n.pt --data datasets/golf_ball_v3

Images are letterboxed to 640x640 exactly as the app does (pad 114). A prediction is correct when it
overlaps an unmatched labelled ball with IoU >= 0.5. Reports precision / recall / F1 at several score
thresholds and AP50 over predictions scoring >= 0.2 (the HEF's NMS threshold, so all formats compare).
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

IN_SIZE = 640
MIN_SCORE = 0.2
THRESHOLDS = (0.2, 0.25, 0.35, 0.5)


def letterbox(img, size=IN_SIZE):
    h, w = img.shape[:2]
    s = min(size / w, size / h)
    nw, nh = round(w * s), round(h * s)
    px, py = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s, px, py


def load_split(data_dir, split):
    imgs = sorted(p for p in glob.glob(os.path.join(data_dir, split, "images", "*"))
                  if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    if not imgs:
        raise SystemExit(f"No images in {os.path.join(data_dir, split, 'images')}")
    gts = []
    for p in imgs:
        lbl = os.path.join(data_dir, split, "labels", os.path.splitext(os.path.basename(p))[0] + ".txt")
        boxes = []
        if os.path.exists(lbl):
            for line in open(lbl):
                f = line.split()
                if len(f) >= 5:
                    cx, cy, w, h = map(float, f[1:5])
                    boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        gts.append(np.array(boxes, np.float32).reshape(-1, 4))
    return imgs, gts


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def match(preds, gt):
    """preds: (N,5) [x1,y1,x2,y2,score] normalised to the original image. Returns per-pred TP flags."""
    order = np.argsort(-preds[:, 4]) if len(preds) else []
    used, tp = set(), np.zeros(len(preds), bool)
    for i in order:
        best, bj = 0.0, -1
        for j, g in enumerate(gt):
            if j not in used and (v := iou(preds[i], g)) > best:
                best, bj = v, j
        if best >= 0.5:
            tp[i] = True
            used.add(bj)
    return tp


def score(all_preds, gts):
    n_gt = sum(len(g) for g in gts)
    scores, flags = [], []
    for p, g in zip(all_preds, gts):
        scores.append(p[:, 4])
        flags.append(match(p, g))
    scores, flags = np.concatenate(scores), np.concatenate(flags)
    res = {"images": len(gts), "balls": n_gt, "thresholds": {}}
    for t in THRESHOLDS:
        keep = scores >= t
        tp = int(flags[keep].sum())
        fp = int(keep.sum()) - tp
        prec, rec = tp / max(tp + fp, 1), tp / max(n_gt, 1)
        res["thresholds"][t] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
                                "tp": tp, "fp": fp, "fn": n_gt - tp}
    # AP50 (all-point interpolation) over predictions >= MIN_SCORE
    order = np.argsort(-scores)
    tpc = np.cumsum(flags[order])
    fpc = np.cumsum(~flags[order])
    rec = tpc / max(n_gt, 1)
    prec = tpc / np.maximum(tpc + fpc, 1)
    mrec = np.concatenate(([0.0], rec, [rec[-1] if len(rec) else 0.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    res["ap50"] = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    return res


def unletterbox(boxes_xyxy_px, s, px, py, w, h):
    b = boxes_xyxy_px.copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - px) / s / w
    b[:, [1, 3]] = (b[:, [1, 3]] - py) / s / h
    return np.clip(b, 0, 1)


def predict_pt(pt, imgs):
    from ultralytics import YOLO
    model = YOLO(pt)
    out = []
    for p in imgs:
        img = cv2.imread(p)
        lb, s, px, py = letterbox(img)
        r = model.predict(lb, imgsz=IN_SIZE, conf=MIN_SCORE, iou=0.7, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy().reshape(-1, 4)
        conf = r.boxes.conf.cpu().numpy().reshape(-1, 1)
        out.append(np.hstack([unletterbox(xyxy, s, px, py, img.shape[1], img.shape[0]), conf]))
    return out


def predict_har(har, imgs, context, batch=16):
    from hailo_sdk_client import ClientRunner, InferenceContext
    runner = ClientRunner(har=har)
    ctx_type = {"quantized": InferenceContext.SDK_QUANTIZED, "fp": InferenceContext.SDK_FP_OPTIMIZED}[context]
    out = []
    with runner.infer_context(ctx_type) as ctx:
        for i in range(0, len(imgs), batch):
            chunk = [cv2.imread(p) for p in imgs[i:i + batch]]
            lbs = [letterbox(img) for img in chunk]
            x = np.stack([cv2.cvtColor(lb, cv2.COLOR_BGR2RGB) for lb, *_ in lbs]).astype(np.float32)
            res = runner.infer(ctx, x)
            res = res[0] if isinstance(res, list) else res
            for img, (lb, s, px, py), o in zip(chunk, lbs, res):
                o = np.asarray(o)
                o = o[0] if o.ndim == 3 else o          # (classes, 5, max_dets) -> class 0
                if o.shape[0] == 5 and o.shape[-1] != 5:
                    o = o.T                              # -> (max_dets, 5): y1, x1, y2, x2, score
                o = o[o[:, 4] >= MIN_SCORE]
                xyxy = o[:, [1, 0, 3, 2]] * IN_SIZE
                out.append(np.hstack([unletterbox(xyxy, s, px, py, img.shape[1], img.shape[0]), o[:, 4:5]]))
    return out


def report(name, r):
    print(f"\n{name}: {r['images']} images, {r['balls']} balls, AP50 {r['ap50']:.3f}")
    print(f"  {'score>=':>8} {'precision':>9} {'recall':>7} {'F1':>6} {'TP':>5} {'FP':>5} {'FN':>5}")
    for t, m in r["thresholds"].items():
        print(f"  {t:>8} {m['precision']:9.3f} {m['recall']:7.3f} {m['f1']:6.3f} {m['tp']:5d} {m['fp']:5d} {m['fn']:5d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pt", help="PyTorch weights (needs ultralytics)")
    g.add_argument("--har", help="optimized HAR, run in the Hailo emulator (needs the DFC)")
    ap.add_argument("--context", choices=["quantized", "fp", "both"], default="both",
                    help="HAR only: 8-bit emulation, the float model, or both (default)")
    ap.add_argument("--data", default="datasets/golf_ball", help="dataset folder with <split>/images, <split>/labels")
    ap.add_argument("--split", default="test")
    ap.add_argument("--json", help="also write the results here")
    args = ap.parse_args()

    imgs, gts = load_split(args.data, args.split)
    results = {}
    if args.pt:
        results[f"pt:{os.path.basename(args.pt)}"] = score(predict_pt(args.pt, imgs), gts)
    else:
        for c in (["fp", "quantized"] if args.context == "both" else [args.context]):
            results[f"har:{os.path.basename(args.har)}:{c}"] = score(predict_har(args.har, imgs, c), gts)
    for name, r in results.items():
        report(name, r)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
