#!/usr/bin/env bash
# Fetch the Alignment Forecasting (AF) data at the commit this project used.
# The upstream repository root has the layout the code expects under datasets/af/.
set -euo pipefail
AF_REPO="https://github.com/YuehHanChen/alignment_forecasting.git"
AF_COMMIT="cb6725e689fa1cdf39df0d798ab83c588ed4be4f"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/datasets/af"

if [[ -f "$DEST/mcq/eval_runner.py" ]]; then
  echo "AF data already present in datasets/af; nothing to do."
  exit 0
fi
if [[ -e "$DEST" ]] && [[ -n "$(ls -A "$DEST")" ]]; then
  echo "datasets/af exists but is incomplete; remove it and rerun." >&2
  exit 1
fi
mkdir -p "$DEST"
git -C "$DEST" init -q
git -C "$DEST" remote add origin "$AF_REPO"
git -C "$DEST" fetch -q --depth 1 origin "$AF_COMMIT"
git -C "$DEST" checkout -q FETCH_HEAD
echo "Fetched AF data at $AF_COMMIT into datasets/af"
