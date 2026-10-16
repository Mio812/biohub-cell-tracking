#!/usr/bin/env bash
# Poll the submissions list until every day-3 ref has a public score, then
# print the five rows and exit (the harness notifies on exit). No decisions here.
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe
C=biohub-cell-tracking-during-development
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
REFS="56241136 56241139 56241144 56241147"
while :; do
  out=$($K competitions submissions $C 2>&1)
  # e-nosweep's ref is whatever the queue submitted after these four (same day, later time)
  eref=$(echo "$out" | grep -E "^[0-9]{8}\s+submission\.csv\s+2026-09-15" | awk '{print $1}' | sort -n | awk -v m=56241147 '$1>m' | head -1)
  pending=0
  for r in $REFS $eref; do
    line=$(echo "$out" | grep -E "^$r\s")
    if ! echo "$line" | grep -qE "COMPLETE\s+0\.[0-9]+"; then pending=1; fi
  done
  if [[ -z "$eref" ]]; then pending=1; fi
  if (( pending == 0 )); then
    echo "$(date -u +%H:%M) UTC: all day-3 reads landed (e-nosweep ref $eref)"
    for r in $REFS $eref; do echo "$out" | grep -E "^$r\s" | awk '{print $1, $(NF-1), $NF}'; done
    exit 0
  fi
  sleep 600
done
