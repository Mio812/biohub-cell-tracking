#!/usr/bin/env bash
# Push the given staged variants one by one, each when fewer than 2 of OUR
# kernels are running. Usage: push_when_free.sh name1 name2 ...
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
ALL="e-dc199-ns c-e-dc199-ns c-e-nosweep c-nosweep c-dc199-ns e-nosweep anatomy-ns c-e-base c-e-dc199 base"
QUEUE=("$@")
while (( ${#QUEUE[@]} > 0 )); do
  running=0
  for k in $ALL; do
    s=$($K kernels status "yuyizhu/biohub-fusion-$k" 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+")
    [[ "$s" == "Status.RUNNING" || "$s" == "Status.QUEUED" ]] && running=$((running+1))
  done
  if (( running < 2 )); then
    k=${QUEUE[0]}
    out=$($K kernels push -p "work/submit_fusion_$k" 2>&1 | tail -1)
    echo "$(date -u +%H:%M) push $k: $out"
    if echo "$out" | grep -q "successfully pushed"; then QUEUE=("${QUEUE[@]:1}"); else sleep 300; fi
  else
    sleep 300
  fi
done
echo "$(date -u +%H:%M) queue empty"
