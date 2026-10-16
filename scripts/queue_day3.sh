#!/usr/bin/env bash
[ -z "$BIOHUB_ALLOW_SUBMIT" ] && { echo "SUBMISSIONS FROZEN 2026-09-27: final pair ticked (56567153 + 56477501). Set BIOHUB_ALLOW_SUBMIT=1 to override."; exit 1; }
# Day-3 queue (UTC 2026-09-15): push e-nosweep when a GPU session frees; at the
# quota reset submit, in this order, each once its visible run is COMPLETE:
#   c-nosweep, nosweep, dc199-ns, detune-ns, e-nosweep
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe; C=biohub-cell-tracking-during-development
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
status() { $K kernels status "yuyizhu/biohub-fusion-$1" 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+"; }
declare -A MSG
MSG[c-nosweep]="FUSION C on nosweep: the public stack with its runtime post-process sweep removed (validator off, the base's selected MOTION_RELINK_TIGHT_UM=5.5 written explicitly) plus our per-sample selector as a final cell (CSV signals over every video, 3-frame DoG-count scan, fallback to our DoG pipeline only on gross failure: count ratio <0.40 or >1.60, <3 edges, <50% frames with nodes, >=5-frame collapse). REGISTERED: public == nosweep == 0.947 (0 of 4 stubs flagged); the hedge slot -- its value is on the private split."
MSG[nosweep]="FUSION nosweep: the public stack (56212973, 0.947) with its runtime post-process sweep removed -- validator off, the sweep's selected value on the base (MOTION_RELINK_TIGHT_UM=5.5) written explicitly. Same pipeline as the scored base, ~1.5 h faster, no in-sample self-tuning stage left. REGISTERED: public == 0.947; this is the base for everything shipped."
MSG[dc199-ns]="FUSION dc199 on nosweep: DeepCenter retrained on all 199 training samples of BOTH embryos (the public model saw 71 samples of one embryo), epoch 2 from two cross-embryo folds; sha256 d34bb9c1... and epoch stamped 202 so the stack's own checksum and expected-epoch guards can only accept this model. REGISTERED: > +0.002 vs 0.947 keep (then this is the shipped main); <= 0 revert to the public model."
MSG[detune-ns]="FUSION detune on nosweep: twelve numeric knobs whose every public single-knob step was <= 0.001 or untested returned to the code defaults (relink bonus, gap-close um, ILP division weight, DeepCenter gap threshold, low-margin max, four short-track-rescue constants, existing-child max, two safe-div caps); mechanism switches and GT-evidenced geometry caps untouched. REGISTERED: public within +-0.003 of 0.947 means those knobs were public-split noise and the de-tuned configuration ships on a tie (equal public, lower variance); <= -0.004 means they carried signal and the tuned values stay."
MSG[e-nosweep]="FUSION E on nosweep: edge consensus -- our own linker (spacing-ratio gate, consensus motion k=12, positions only, no images) re-links the stack's final nodes and the stack's edge is kept only if we would draw it too; division edges never vetoed. The one externally validated out-of-sample gain on this lineage (an HOCT consensus veto: +0.0040 [+0.0006,+0.0058] on a 20-video holdout, 0.000 public). Local: 0.1% of edges removed on the stubs, 0 true edges lost. REGISTERED: expected public == base; ship if >= base - 0.001."
pushed=0; declare -A SUB
while :; do
  running=0
  for k in dc199-ns detune-ns e-nosweep; do s=$(status "$k"); [[ "$s" == "Status.RUNNING" || "$s" == "Status.QUEUED" ]] && running=$((running+1)); done
  if (( pushed == 0 )) && (( running < 2 )); then
    out=$($K kernels push -p work/submit_fusion_e-nosweep 2>&1 | tail -1); echo "$(date -u +%H:%M) push e-nosweep: $out"
    echo "$out" | grep -q "successfully pushed" && pushed=1
  fi
  for k in c-nosweep nosweep dc199-ns detune-ns e-nosweep; do
    [[ -n "${SUB[$k]}" ]] && continue
    if [[ "$(status "$k")" == "Status.COMPLETE" ]]; then
      out=$($K competitions submit $C -k "yuyizhu/biohub-fusion-$k" -v 1 -f submission.csv -m "${MSG[$k]}" 2>&1 | tail -1)
      echo "$(date -u +%H:%M) submit $k: $out"
      echo "$out" | grep -qiE "remaining" && SUB[$k]=1
      echo "$out" | grep -qi "daily" && { echo "daily limit hit; will retry after reset"; }
    fi
  done
  n=0; for k in c-nosweep nosweep dc199-ns detune-ns e-nosweep; do [[ -n "${SUB[$k]}" ]] && n=$((n+1)); done
  (( n >= 5 )) && { echo "ALL FIVE DAY-3 READS SUBMITTED"; exit 0; }
  sleep 600
done
