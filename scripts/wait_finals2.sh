#!/usr/bin/env bash
# Exit when both base-pair finals have been PUSHED and their visible runs are COMPLETE (or ERROR).
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
while :; do
  a=$($K kernels status yuyizhu/biohub-fusion-c-e-base 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+")
  b=$($K kernels status yuyizhu/biohub-fusion-c-e-dc199 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+")
  echo "$(date -u +%H:%M) c-e-base=${a:-not-pushed} c-e-dc199=${b:-not-pushed}"
  if [[ "$a" =~ COMPLETE|ERROR ]] && [[ "$b" =~ COMPLETE|ERROR ]]; then exit 0; fi
  sleep 600
done
