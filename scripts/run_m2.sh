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
FINALS=(c-m-j-e-base)
declare -A MSG VER
MSG[c-m-j-e-base]="SLOT 1 v2 (registered before its read): c-m-j-e-base v1 56385833 (0.950) with two changes that do not touch the mechanism: (1) fp32 inference in the M cell (v1 used bf16 autocast, emulated on a T4 at 34 s/video, so the 11-h deadline probably cut the last videos of the hidden run; v2 runs ~10x faster with full coverage); (2) theta 0.85 instead of 0.815, now from the OUT-OF-FOLD 3-seed ensemble CV on the 87 GT films (+0.0082 after E+->J2, 44b6 +0.0027 / 6bba +0.0094, div TP +18 / FP +10) instead of in-sample count matching. REGISTERED: read >= 0.950 -> slot 1 = this ref (full coverage, out-of-fold theta); read < 0.950 -> slot 1 stays 56385833."
log() { echo "$(date -u +%m-%d\ %H:%M) $*"; }

.venv/Scripts/python.exe scripts/verify_final.py --name c-m-j-e-base --expect "" --expect-e --expect-j --expect-m --expect-c | tail -1 | grep -q "VERIFY OK" || { log "c-m-j-e-base failed verification; abort"; exit 1; }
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
