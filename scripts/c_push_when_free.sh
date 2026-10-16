#!/usr/bin/env bash
[ -z "$BIOHUB_ALLOW_SUBMIT" ] && { echo "SUBMISSIONS FROZEN 2026-09-27: final pair ticked (56567153 + 56477501). Set BIOHUB_ALLOW_SUBMIT=1 to override."; exit 1; }
# Push C (on the base) once stack3 and diverge45 have been pushed and a GPU
# session is free; submit it once its visible run is COMPLETE.
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe; C=biohub-cell-tracking-during-development
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
status() { $K kernels status "yuyizhu/biohub-fusion-$1" 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+"; }
pushed=0
while :; do
  s3=$(status stack3); s4=$(status diverge45)
  if [[ -n "$s3" && -n "$s4" ]]; then
    running=0
    for k in sec025 det096 stack3 diverge45 c-base; do
      s=$(status "$k"); [[ "$s" == "Status.RUNNING" || "$s" == "Status.QUEUED" ]] && running=$((running+1))
    done
    if (( pushed == 0 )) && (( running < 2 )); then
      out=$($K kernels push -p work/submit_fusion_c-base 2>&1 | tail -1); echo "$(date +%H:%M) push c-base: $out"
      echo "$out" | grep -q "successfully pushed" && pushed=1
    fi
    if (( pushed == 1 )) && [[ "$(status c-base)" == "Status.COMPLETE" ]]; then
      out=$($K competitions submit $C -k yuyizhu/biohub-fusion-c-base -v 1 -f submission.csv -m "FUSION C on base: the public stack (56212973, 0.947) plus our per-sample selector as a final cell -- count ratio vs our DoG (flag <0.40 or >1.60), <3 edges, <50% frames with nodes, >=5-frame collapse -- replacing only flagged samples with our DoG pipeline. REGISTERED: public == base (selector fires on gross failure only; 0 of 4 stubs flagged); this is the hedge slot, its value is on the private split." 2>&1 | tail -1)
      echo "$(date +%H:%M) submit c-base: $out"; exit 0
    fi
    if [[ "$(status c-base)" == "Status.ERROR" ]]; then echo "$(date +%H:%M) c-base ERROR -- read its log"; exit 1; fi
  fi
  sleep 300
done
