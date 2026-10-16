#!/usr/bin/env bash
# Exit when the three 09-16 submissions have public scores.
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe; C=biohub-cell-tracking-during-development
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
while :; do
  out=$($K competitions submissions $C 2>&1)
  n=0
  for r in 56264586 56264591 56264598; do echo "$out" | grep -E "^$r\s" | grep -qE "COMPLETE\s+0\.[0-9]+" && n=$((n+1)); done
  if (( n == 3 )); then echo "$(date -u +%H:%M) all three landed"; for r in 56264586 56264591 56264598; do echo "$out" | grep -E "^$r\s" | awk '{print $1, $(NF-1), $NF}'; done; exit 0; fi
  sleep 900
done
