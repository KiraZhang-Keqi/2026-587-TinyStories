#!/usr/bin/env bash
# Train the four sizes one after another (about 2.2 hours on one A100), then evaluate,
# generate stories and make the report. Run it inside tmux.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
RUNS="m1 m5 m20 m90"
for r in $RUNS; do
  if [ -f "out/$r/ckpt.pt" ] && grep -q '"type": "final"' "out/$r/log.jsonl" 2>/dev/null; then
    echo "== $r already finished, skipping"; continue
  fi
  echo "== training $r ($(date))"
  python train.py "configs/$r.py" 2>&1 | tee "logs/$r.txt"
done
OUTS=$(for r in $RUNS; do printf "out/%s " "$r"; done)
python eval_bpb.py $OUTS 2>&1 | tee logs/eval_bpb.txt
python generate.py $OUTS 2>&1 | tee logs/generate.txt
python report.py $OUTS
echo "== all done ($(date)). Next: python judge.py prepare $OUTS"
