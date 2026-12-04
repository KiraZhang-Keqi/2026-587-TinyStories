#!/usr/bin/env bash
# Optional: wide-and-shallow vs narrow-and-deep at ~20M (about 1 hour). m20 is the middle one.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
for r in m20_wide m20_deep; do
  echo "== training $r ($(date))"
  python train.py "configs/$r.py" 2>&1 | tee "logs/$r.txt"
done
python eval_bpb.py out/m20_wide out/m20_deep
python generate.py out/m20_wide out/m20_deep
