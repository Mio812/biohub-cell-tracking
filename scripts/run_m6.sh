#!/usr/bin/env bash
[ -z "$BIOHUB_ALLOW_SUBMIT" ] && { echo "SUBMISSIONS FROZEN 2026-09-27: final pair ticked (56567153 + 56477501). Set BIOHUB_ALLOW_SUBMIT=1 to override."; exit 1; }
# When the weekly GPU quota is back (Saturday): push the two finals one after the other, wait for
# their visible runs, submit each with its fixed message, and print the refs to record.
# Quota-safe: a run that errors within 10 minutes of its push is treated as "quota not back yet /
# session not started" and re-pushed an hour later (up to 14 times = 14 h); a run that errors after
# running for longer is a real failure -> that final is NOT submitted and the script says so.
# Usage (v4, wide-field M): powershell Start-Process ... bash scripts/run_m6.sh > work/run_m6.log
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe; C=biohub-cell-tracking-during-development
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
FINALS=(c-m-j-e-base)
declare -A MSG VER
MSG[c-m-j-e-base]="SLOT 1 v6 (registered before its read): v5 56462011 (z+-6 detector, theta 0.70) with the D80 fork veto threshold raised from 0.1 to 0.4. D88 sweep on the 87 GT films with out-of-fold scores (registered before the numbers, decided on TP loss and bed total only): division TP stays +23 through theta_v 0.4 and falls at 0.5; bed total 0.1 -> +0.01542, 0.2 -> +0.01587, 0.3 -> +0.01605, 0.4 -> +0.01619 (44b6 +0.0108, 6bba +0.0173), 0.5 -> +0.01558 with a TP lost. The bed sees the whole cost of a veto (all 151 GT divisions are scored) and only part of the benefit (it scores annotated fork parents; the cell scores every fork), so raising the threshold is the safe direction. theta_kid unchanged at 0.5; theta_v is now a build-time constant in the notebook, not a dataset field. REGISTERED (amended 09-22 14:25 UTC, before v4/v5 read): slot 1 = the candidate with the strongest bed evidence (v6 > v5 > v4 > v3); a public read can only VETO it, and only when it falls more than 2 sd of that pair public-draw noise below an earlier candidate. Slot 2 stays 56347472."
log() { echo "$(date -u +%m-%d\ %H:%M) $*"; }

.venv/Scripts/python.exe scripts/verify_final.py --name c-m-j-e-base --expect "" --expect-e --expect-j --expect-m widez --expect-theta-v 0.4 --expect-c | tail -1 | grep -q "VERIFY OK" || { log "c-m-j-e-base failed verification; abort"; exit 1; }
log "VERIFY OK"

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
