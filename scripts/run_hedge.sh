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
FINALS=(c-j-e-nosym)
declare -A MSG VER
MSG[c-j-e-nosym]="SLOT 2 CANDIDATE (registered before its read): slot 1 (c-j-e-base 56347472 = 0.948) with ONE change -- the safe-division sister-symmetry gate off (BIOHUB_SAFE_DIV_SISTER_SYMMETRY_TAU 0.6 -> 0). D48/D49 on 87 GT films with the production graphs: the gate rejects 35 of 36 true orphan daughter pairs because the detector puts the parent on one pole (1.8 vs 8.8 um); with it off div TP +11 / FP +50, +0.0031 (44b6) / +0.0016 (6bba), projected +0.0005 on the hidden film mix. Under Kaggle max-of-two this can only add. REGISTERED: read is a veto only; < 0.947 -> slot 2 stays c-j-e-dc199 56347474."
log() { echo "$(date -u +%m-%d\ %H:%M) $*"; }

for k in "${FINALS[@]}"; do
  .venv/Scripts/python.exe scripts/verify_final.py --name "$k" --expect nosym --expect-e --expect-j --expect-c | tail -1 | grep -q "VERIFY OK" || { log "$k failed verification; abort"; exit 1; }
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
