"""Extract the Roboflow golf-ball export and merge all 13 labels into one class (golf_ball)."""
import sys
import zipfile
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "../Golf Balls.v1i.yolov8.zip")
DST = Path(sys.argv[2] if len(sys.argv) > 2 else "datasets/golf_ball")

with zipfile.ZipFile(SRC) as z:
    for name in z.namelist():
        if not name.startswith(("train/", "valid/", "test/")) or name.endswith("/"):
            continue
        out = DST / name
        out.parent.mkdir(parents=True, exist_ok=True)
        data = z.read(name)
        if name.endswith(".txt") and "/labels/" in name:
            lines = [l.split() for l in data.decode().splitlines()]
            data = "\n".join("0 " + " ".join(f[1:5]) for f in lines if len(f) >= 5).encode()
        out.write_bytes(data)

(DST / "data.yaml").write_text(
    f"path: {DST.resolve()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
    "nc: 1\nnames: ['golf_ball']\n"
)
for split in ("train", "valid", "test"):
    print(split, len(list((DST / split / "images").iterdir())), "images")
