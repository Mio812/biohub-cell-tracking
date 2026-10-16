#!/usr/bin/env bash
[ -z "$BIOHUB_ALLOW_SUBMIT" ] && { echo "SUBMISSIONS FROZEN 2026-09-27: final pair ticked (56567153 + 56477501). Set BIOHUB_ALLOW_SUBMIT=1 to override."; exit 1; }
# Drive the stacking program's queue against Kaggle's two limits:
#   * at most 2 GPU kernel sessions at once  -> push the next staged variant
#     only when a session frees
#   * 5 submissions a day                      -> submit each variant once its
#     visible run is COMPLETE, in queue order
# Every submission here is a pre-registered read (see EDA_FINDINGS, "Toward
# 0.95"); the messages are fixed below so nothing is composed at run time.
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe
C=biohub-cell-tracking-during-development
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1

declare -A MSG
MSG[sec025]="FUSION sec025: base 56212973 (0.947) + ONE line, SECONDARY_EDGE_WEIGHT 0.15 -> 0.25 (public single-knob +0.001, busyaprime 56065642). REGISTERED: > 0 enters the combination; <= 0 stays out."
MSG[det096]="FUSION det096: base 56212973 (0.947) + DET_THRESHOLD 0.965 -> 0.96 (and the notebook's own drift guard updated to match; two lines). Public single-knob +0.001, twice (56053765, 56066524). REGISTERED: > 0 enters the combination; <= 0 stays out."
MSG[stack3]="FUSION stack3: base + the three evidence-backed knobs together (DIVERGE_UM 4.0, DET_THRESHOLD 0.96, SECONDARY_EDGE_WEIGHT 0.25). REGISTERED: must read >= (sum of the single deltas - 0.002) or the parts overlap and the largest single ships alone."
MSG[diverge45]="FUSION diverge45: base + DIVERGE_UM 2.25 -> 4.5, the actual peak of the nine-point public sweep (4.5: 0.936 vs 4.0: 0.935 on a 0.923 base). REGISTERED: read against diverge40; the higher of the two enters the combination."

PUSH_QUEUE=(stack3 diverge45)
SUBMIT_QUEUE=(sec025 det096 stack3 diverge45)
declare -A SUBMITTED

status() { $K kernels status "yuyizhu/biohub-fusion-$1" 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+"; }

while :; do
  running=0
  for k in sec025 det096 stack3 diverge45; do
    s=$(status "$k")
    [[ "$s" == "Status.RUNNING" || "$s" == "Status.QUEUED" ]] && running=$((running+1))
  done
  # push the next staged variant when a GPU session is free
  if (( running < 2 )) && (( ${#PUSH_QUEUE[@]} > 0 )); then
    k=${PUSH_QUEUE[0]}
    out=$($K kernels push -p "work/submit_fusion_$k" 2>&1 | tail -1)
    echo "$(date +%H:%M) push $k: $out"
    if echo "$out" | grep -q "successfully pushed"; then PUSH_QUEUE=("${PUSH_QUEUE[@]:1}"); fi
  fi
  # submit each COMPLETE variant once, in order
  for k in "${SUBMIT_QUEUE[@]}"; do
    [[ -n "${SUBMITTED[$k]}" ]] && continue
    if [[ "$(status "$k")" == "Status.COMPLETE" ]]; then
      # det096's usable version is 2 (v1 died on the notebook's drift guard)
      ver=1; [[ "$k" == "det096" ]] && ver=2
      out=$($K competitions submit $C -k "yuyizhu/biohub-fusion-$k" -v $ver -f submission.csv -m "${MSG[$k]}" 2>&1 | tail -1)
      echo "$(date +%H:%M) submit $k: $out"
      if echo "$out" | grep -qiE "remaining|success"; then SUBMITTED[$k]=1; fi
      if echo "$out" | grep -qi "daily"; then echo "daily limit reached; stopping"; exit 0; fi
    fi
  done
  done_all=1
  for k in "${SUBMIT_QUEUE[@]}"; do [[ -z "${SUBMITTED[$k]}" ]] && done_all=0; done
  (( done_all )) && { echo "ALL FOUR VARIANTS SUBMITTED"; exit 0; }
  sleep 300
done
