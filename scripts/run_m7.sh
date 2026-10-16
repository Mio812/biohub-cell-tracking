#!/usr/bin/env bash
[ -z "$BIOHUB_ALLOW_SUBMIT" ] && { echo "SUBMISSIONS FROZEN 2026-09-27: final pair ticked (56567153 + 56477501). Set BIOHUB_ALLOW_SUBMIT=1 to override."; exit 1; }
echo "RETIRED 2026-09-25: v7 (theta 0.65) was dropped (D106). The ticked pair is 56567153 + 56477501. Not running."; exit 1
# When the weekly GPU quota is back (Saturday): push the two finals one after the other, wait for
# their visible runs, submit each with its fixed message, and print the refs to record.
# Quota-safe: a run that errors within 10 minutes of its push is treated as "quota not back yet /
# session not started" and re-pushed an hour later (up to 14 times = 14 h); a run that errors after
# running for longer is a real failure -> that final is NOT submitted and the script says so.
# Usage (v4, wide-field M): powershell Start-Process ... bash scripts/run_m7.sh > work/run_m7.log
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe; C=biohub-cell-tracking-during-development
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
FINALS=(c-m-j-e-base)
declare -A MSG VER
MSG[c-m-j-e-base]="SLOT 1 v7 (registered before its read): v6 56477501 (widez detector, veto 0.4) with the mitosis add threshold lowered 0.70 -> 0.65. Why, and the rule it passed (D102/D103, registered before the numbers): the 87-film bed carries ~13 percent artefact frames and 36 of its films are artefact-heavy, while the hidden set is under 2 percent - J2 measured +0.0138 on artefact-heavy films against +0.0014 on artefact-light ones, so every aggregate we take is dominated by films unlike the target. Re-choosing theta on the 29 artefact-light films with the DEPLOYED veto (every fork parent scored out-of-fold, D100): theta 0.65 = +0.01749 against 0.70s +0.01447 on that subset (bar was +0.002), +0.01671 against +0.01606 on the full bed, and above 0.70 on both embryos light subsets. Honest limit of the evidence: the change is +2 division TP for +3 FP on the full bed (+2 TP for +1 FP on artefact-light films), which is inside Poisson noise on two events; the count-level value is +0.0002 full-bed and about +0.0018 if the artefact-light reading is what transfers. REGISTERED: this is an additional candidate, not a replacement. Slot 1 stays 56477501 unless this reads higher; read as a veto only."
log() { echo "$(date -u +%m-%d\ %H:%M) $*"; }

.venv/Scripts/python.exe scripts/verify_final.py --name c-m-j-e-base --expect "" --expect-e --expect-j --expect-m widez --expect-theta 0.65 --expect-theta-v 0.4 --expect-c | tail -1 | grep -q "VERIFY OK" || { log "c-m-j-e-base failed verification; abort"; exit 1; }
log "VERIFY OK"

status_of() { $K kernels status "yuyizhu/biohub-fusion-$1" 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+"; }

run_one() {   # push, wait for the visible run, retry hourly while the quota is not back; sets VER[$1]
  local k=$1 attempt=0 out ver s t_push t_now
  while (( attempt < 80 )); do
    attempt=$((attempt + 1))
    out=$($K kernels push -p "work/submit_fusion_$k" 2>&1 | tail -1); log "push $k (attempt $attempt): $out"
    if ! echo "$out" | grep -q "successfully pushed"; then log "push refused (quota?); retry in 1 h"; sleep 3600; continue; fi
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
