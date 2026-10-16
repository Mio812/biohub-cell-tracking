#!/usr/bin/env bash
# Wait for the anatomy kernel, then download its output (submission.csv on the
# 87 division-bearing training films + run_stats + log) to work/anatomy_out/.
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
while :; do
  s=$($K kernels status yuyizhu/biohub-fusion-anatomy-ns 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+")
  echo "$(date -u +%H:%M) anatomy-ns $s"
  if [[ "$s" == "Status.COMPLETE" ]]; then
    mkdir -p work/anatomy_out
    $K kernels output yuyizhu/biohub-fusion-anatomy-ns -p work/anatomy_out 2>&1 | tail -2
    ls -la work/anatomy_out | head; exit 0
  fi
  if [[ "$s" == "Status.ERROR" || "$s" == "Status.CANCELLED" ]]; then echo "anatomy-ns failed: $s"; exit 1; fi
  sleep 600
done
