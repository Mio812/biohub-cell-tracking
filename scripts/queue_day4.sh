#!/usr/bin/env bash
[ -z "$BIOHUB_ALLOW_SUBMIT" ] && { echo "SUBMISSIONS FROZEN 2026-09-27: final pair ticked (56567153 + 56477501). Set BIOHUB_ALLOW_SUBMIT=1 to override."; exit 1; }
# Day 4 (2026-09-16 UTC): submit the two final-slot candidates once their
# visible runs are COMPLETE. Usage: queue_day4.sh E|noE
#   E   : slot 1 = c-e-nosweep v1, slot 2 = c-e-dc199-ns v1
#   noE : slot 1 = c-nosweep v2,   slot 2 = c-dc199-ns v1
# Messages are fixed here; nothing is composed after a number exists.
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe
C=biohub-cell-tracking-during-development
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
MODE=${1:?E or noE}

declare -A MSG VER
MSG[c-e-nosweep]="FINAL SLOT 1 candidate: nosweep (56241139, 0.946; = base configuration, sweep removed) + E (edge consensus with our positions-only linker; 87 GT films +0.0005, public read 56241539) + C in catastrophe-only mode (fires on < 3 edges or < 50% frames with nodes; 0 of 87 GT films) -- both wrapper cells guarded: any failure restores the stack's rows. REGISTERED: read once as a veto; <= 0.943 drops this slot back to e-nosweep 56241539."
MSG[c-e-dc199-ns]="FINAL SLOT 2 candidate: nosweep + our both-embryo DeepCenter veto model (dc199-ns 56241144, 0.945; sha d34bb9c1, epoch 202) + E + C (catastrophe-only), guarded. Chosen as the decorrelated second draw for a max-of-two final, not by its read. REGISTERED: read once as a veto; <= 0.943 drops this slot back to dc199-ns 56241144."
MSG[c-nosweep]="FINAL SLOT 1 candidate (E not shipped): nosweep (56241139, 0.946) + C in catastrophe-only mode (< 3 edges or < 50% frames with nodes; 0 of 87 GT films), guarded. REGISTERED: veto read; <= 0.943 drops this slot back to nosweep 56241139."
MSG[c-dc199-ns]="FINAL SLOT 2 candidate (E not shipped): nosweep + our both-embryo DeepCenter veto model (dc199-ns 56241144) + C (catastrophe-only), guarded; the decorrelated second draw for a max-of-two final. REGISTERED: veto read; <= 0.943 drops this slot back to dc199-ns 56241144."
VER[c-e-nosweep]=1; VER[c-e-dc199-ns]=1; VER[c-nosweep]=2; VER[c-dc199-ns]=1
MSG[c-e-base]="FINAL SLOT 1: the public stack V30 verbatim (base 56212973, 0.947, runtime sweep on -- the block's exact configuration) + E (edge consensus with our positions-only linker: 87 GT films +0.0005, public read 56241539 = its base) + C in catastrophe-only mode (fires on < 3 edges or < 50% frames with nodes; 0 of 87 GT films). Both appended cells are guarded: any failure restores the stack's rows. REGISTERED: read once as a veto; <= 0.944 drops this slot back to the base 56212973."
MSG[c-e-dc199]="FINAL SLOT 2: base 56212973 + our both-embryo DeepCenter veto model (sha d34bb9c1, epoch 202; the public model saw 44b6 only; dc199-ns read 56241144 = -0.001 vs its base, noise-level) + E + C (catastrophe-only), guarded. The decorrelated second draw for a max-of-two final, chosen on structure, not by its read. REGISTERED: read once as a veto; <= 0.944 drops this slot back to the base 56212973."
VER[c-e-base]=1; VER[c-e-dc199]=1
MSG[j-e-nosweep]="J READ: nosweep (56241139, 0.946) + E + J. J = jump-aware relink: the field of view jumps 5-17 um at ~6% of frame transitions (frozen duplicate frames, stage jumps); FFT cross-correlation of consecutive volumes measures the global shift and the stack's edges at those transitions are replaced by shift-compensated mutual nearest neighbours where the stack disagreed with them (parameters 4.0 / 3.5 / 0.5 fixed before any read). On 87 GT training films with the exact production graphs: +0.0051 (44b6 +0.0045, 6bba +0.0052), edge TP +121 / FP -260, no film worse than -0.001. REGISTERED: expected public +0.003 to +0.006; a read <= 0.943 (nosweep - 0.003) vetoes J."
VER[j-e-nosweep]=1
MSG[base]="DETERMINISM PROBE: flexonafft/biohub-harmonic-fusion V30 verbatim, byte-identical to the base submission 56212973 (0.947), re-pushed as v2 and re-run. Three sweep-path reads sit at 0.947 and three nosweep-path reads at 0.946 while the visible stub outputs are byte-identical; this read measures the run-to-run spread of one fixed notebook on the hidden set. REGISTERED: informational only; never a final selection (it is the base itself)."
VER[base]=2

if [[ "$MODE" == "E" ]]; then QUEUE=(c-e-base c-e-dc199 j-e-nosweep); elif [[ "$MODE" == "E+probe" ]]; then QUEUE=(c-e-base c-e-dc199 base); elif [[ "$MODE" == "E-ns" ]]; then QUEUE=(c-e-nosweep c-e-dc199-ns); else QUEUE=(c-nosweep c-dc199-ns); fi
# the day-3 quota is spent: hold until the UTC day rolls over
while [[ "$(date -u +%Y-%m-%d)" < "2026-09-16" ]]; do sleep 600; done
echo "$(date -u +%H:%M) quota day 2026-09-16 reached; submitting when visible runs are COMPLETE"
declare -A DONE
status() { $K kernels status "yuyizhu/biohub-fusion-$1" 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+"; }
while :; do
  for k in "${QUEUE[@]}"; do
    [[ -n "${DONE[$k]}" ]] && continue
    s=$(status "$k")
    if [[ "$s" == "Status.COMPLETE" ]]; then
      out=$($K competitions submit $C -k "yuyizhu/biohub-fusion-$k" -v "${VER[$k]}" -f submission.csv -m "${MSG[$k]}" 2>&1 | tail -1)
      echo "$(date -u +%H:%M) submit $k v${VER[$k]}: $out"
      if echo "$out" | grep -qiE "remaining|success"; then DONE[$k]=1; fi
    elif [[ "$s" == "Status.ERROR" ]]; then
      echo "$(date -u +%H:%M) $k visible run ERROR -- not submitted"; DONE[$k]=err
    fi
  done
  all=1; for k in "${QUEUE[@]}"; do [[ -z "${DONE[$k]}" ]] && all=0; done
  (( all )) && { echo "$(date -u +%H:%M) day-4 queue finished"; exit 0; }
  sleep 600
done
