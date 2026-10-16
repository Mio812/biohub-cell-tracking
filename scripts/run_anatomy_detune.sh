#!/usr/bin/env bash
# After the finals' visible runs (2 concurrent GPU sessions) are done: push the de-tuned notebook on the
# 87 GT films (anatomy-detune-ns), wait, download its output to work/anatomy_detune_out/.
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe; export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
log() { echo "$(date -u +%m-%d\ %H:%M) $*"; }
status_of() { $K kernels status "yuyizhu/biohub-fusion-$1" 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+"; }
while :; do
  busy=0
  for k in c-j-e-base c-j-e-detune c-j-e-dc199; do s=$(status_of "$k"); [[ "$s" =~ RUNNING|QUEUED ]] && busy=$((busy + 1)); done
  grep -q "record the refs" work/run_finals.log 2>/dev/null && busy=0
  (( busy == 0 )) && break
  log "waiting: $busy final(s) still running"; sleep 600
done
for attempt in 1 2 3 4 5 6; do
  out=$($K kernels push -p work/submit_fusion_anatomy-detune-ns 2>&1 | tail -1); log "push anatomy-detune-ns: $out"
  echo "$out" | grep -q "successfully pushed" && break; sleep 900
done
sleep 120
while :; do
  s=$(status_of anatomy-detune-ns); log "anatomy-detune-ns $s"
  [[ "$s" =~ COMPLETE|ERROR|CANCEL ]] && break; sleep 600
done
if [[ "$s" == "Status.COMPLETE" ]]; then
  mkdir -p work/anatomy_detune_out; $K kernels output yuyizhu/biohub-fusion-anatomy-detune-ns -p work/anatomy_detune_out 2>&1 | tail -2
  ls -la work/anatomy_detune_out | head; log "DOWNLOADED anatomy-detune-ns"
else
  log "anatomy-detune-ns failed: $s"
fi
