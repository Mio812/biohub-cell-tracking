#!/usr/bin/env bash
[ -z "$BIOHUB_ALLOW_SUBMIT" ] && { echo "SUBMISSIONS FROZEN 2026-09-27: final pair ticked (56567153 + 56477501). Set BIOHUB_ALLOW_SUBMIT=1 to override."; exit 1; }
# When the weekly GPU quota is back (Saturday): push the two finals one after the other, wait for
# their visible runs, submit each with its fixed message, and print the refs to record.
# Quota-safe: a run that errors within 10 minutes of its push is treated as "quota not back yet /
# session not started" and re-pushed an hour later (up to 14 times = 14 h); a run that errors after
# running for longer is a real failure -> that final is NOT submitted and the script says so.
# Usage: nohup bash scripts/run_finals.sh > work/run_finals.log 2>&1 &
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe; C=biohub-cell-tracking-during-development
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
FINALS=(c-j-e-base c-j-e-dc199)   # c-hoct withdrawn 2026-09-17 (D69-D72)
declare -A MSG VER
MSG[c-j-e-base]="FINAL SLOT 1: the public stack V30 verbatim (base 56212973, 0.947; c-e-base 56264586 read 0.947) + E+ (edge consensus with our positions-only linker plus orphan re-attachment; 87 GT films +0.0007, +0.0003 on artefact-free transitions) + J2 (jump-aware relink: image-measured global shifts, compensated relink where the stack disagrees; +0.0085 with E+ on 87 GT films; the hidden set has < 2% frozen frames per probe 56276169 so J2 is option value) + C (catastrophe-only). All appended cells guarded (any failure restores the stack's rows). REGISTERED: read once as a veto; <= 0.944 -> fall back to c-e-base 56264586."
MSG[c-j-e-dc199]="FINAL SLOT 2: base + our both-embryo DeepCenter veto model (c-e-dc199 56264591 read 0.947) + E+ + J2 + C, guarded; the decorrelated second draw for a max-of-two final. REGISTERED: read once as a veto; <= 0.944 -> fall back to c-e-dc199 56264591."
log() { echo "$(date -u +%m-%d\ %H:%M) $*"; }

for k in "${FINALS[@]}"; do
  .venv/Scripts/python.exe scripts/verify_final.py --name "$k" --expect "$([[ $k == *dc199* ]] && echo dc199 || echo '')" --expect-e --expect-j --expect-c | tail -1 | grep -q "VERIFY OK" || { log "$k failed verification; abort"; exit 1; }
  log "$k VERIFY OK"
done

status_of() { $K kernels status "yuyizhu/biohub-fusion-$1" 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+"; }

run_one() {   # push, wait for the visible run, retry hourly while the quota is not back; sets VER[$1]
  local k=$1 attempt=0 out ver s t_push t_now
  while (( attempt < 14 )); do
    attempt=$((attempt + 1))
    out=$($K kernels push -p "work/submit_fusion_$k" 2>&1 | tail -1); log "push $k (attempt $attempt): $out"
    if ! echo "$out" | grep -q "successfully pushed"; then sleep 900; continue; fi
    ver=$(echo "$out" | grep -oE "version [0-9]+" | grep -oE "[0-9]+"); t_push=$(date +%s)
    sleep 120
    while :; do
      s=$(status_of "$k"); t_now=$(date +%s); log "$k v$ver $s ($(( (t_now - t_push) / 60 )) min)"
      [[ "$s" =~ COMPLETE|ERROR|CANCEL ]] && break
      (( t_now - t_push > 6 * 3600 )) && { log "$k v$ver still $s after 6 h; giving up on this final"; return 1; }
      sleep 300
    done
    if [[ "$s" == "Status.COMPLETE" ]]; then VER[$k]=$ver; log "$k v$ver COMPLETE"; return 0; fi
    if (( t_now - t_push < 600 )); then
      log "$k v$ver $s within 10 min of the push -> quota/session not available yet; retry in 1 h"
      sleep 3600
    else
      log "$k v$ver $s after $(( (t_now - t_push) / 60 )) min -> real failure; NOT submitted"; return 1
    fi
  done
  log "$k: quota never came back in 14 attempts; NOT submitted"; return 1
}

for k in "${FINALS[@]}"; do run_one "$k" || true; done

for k in "${FINALS[@]}"; do
  [[ -n "${VER[$k]}" ]] || { log "skip submit $k (no completed version)"; continue; }
  out=$($K competitions submit $C -k "yuyizhu/biohub-fusion-$k" -v "${VER[$k]}" -f submission.csv -m "${MSG[$k]}" 2>&1 | tail -1)
  log "submit $k v${VER[$k]}: $out"
done
sleep 60
$K competitions submissions $C 2>&1 | grep -E "^56" | head -3 | awk '{print $1, $2, $3}'
log "record the refs in docs/FINAL_CHECKLIST.md; reads land ~9 h later; tick both by ref on 09-24"
