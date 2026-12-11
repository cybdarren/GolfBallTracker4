#!/usr/bin/env bash
# Run the tracker from this repo's venv. Arguments pass through, e.g.  ./run.sh --input rpi --fps 60
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
[[ -x "$DIR/.venv/bin/python" ]] || { echo "No $DIR/.venv. Deploy with ./deploy.sh from the dev machine (see README)." >&2; exit 1; }
export DISPLAY="${DISPLAY:-:0}"
cd "$DIR"
exec "$DIR/.venv/bin/python" -m golf_ball_tracker "$@"
