#!/usr/bin/env bash
[ -z "$BIOHUB_ALLOW_SUBMIT" ] && { echo "SUBMISSIONS FROZEN 2026-09-27: final pair ticked (56567153 + 56477501). Set BIOHUB_ALLOW_SUBMIT=1 to override."; exit 1; }
# K953 final (default c-m-j-k953-dl9 = the 0.953 base with its repair deadline at 9 h, + J2 + M + veto + C, no E):
# push, wait for the visible run, GATE on its log, submit with the registered message, print the ref.
# Rule registered in docs/FINAL_CHECKLIST.md ("K953 outcome" / D123) before any read. Run in YOUR OWN terminal
# (background jobs die with the Claude session):
#     bash scripts/run_k953.sh > work/run_k953.log 2>&1                  # primary: c-m-j-k953-dl9
#     bash scripts/run_k953.sh c-m-j-k953 > work/run_k953b.log 2>&1      # fallback ONLY if dl9's hidden run errors
#     bash scripts/run_k953.sh c-m-j-k953-dl9 --version N               # recovery: version N already COMPLETE, gate + submit only
# Quota-safe like run_m7.sh: a run that errors within 10 min of its push = quota not back yet -> re-push an hour later.
cd /d/kaggle/Biohub || exit 1
K=.venv/Scripts/kaggle.exe; C=biohub-cell-tracking-during-development
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
k=${1:-c-m-j-k953-dl9}
case $k in
  c-m-j-k953-dl9) EXP="deadline9"; WHAT="0.953 base with its repair deadline 7.5 h -> 9 h (D123: at 7.5 h 33-74 percent of the 199 hidden videos would skip repair, a mode the bed never measured)";;
  c-m-j-k953)     EXP="";          WHAT="0.953 base verbatim (fallback: the dl9 hidden run errored)";;
  *) echo "unknown candidate $k"; exit 1;;
esac
MSG="K953 SECOND TICKET (rule registered before its read): $WHAT + J2 + M (widez, theta 0.70, veto 0.4) + C; E dropped (negative on 44b6 on the new base). Bed, 87 GT films, out-of-fold: vs v6 all +0.0123, artefact-light +0.0028, 44b6 -0.0012 -> fails the rule to REPLACE v6; submitted as the max-of-two partner of v6 56477501. Read is a veto only (> 0.950)."
log() { echo "$(date -u +%m-%d\ %H:%M) $*"; }

.venv/Scripts/python.exe scripts/verify_final.py --name $k --base-nb work/submit_fusion_k953/biohub-fusion-k953.ipynb --expect "$EXP" --expect-j --expect-m widez --expect-theta 0.70 --expect-theta-v 0.4 --expect-c | tail -1 | grep -q "VERIFY OK" || { log "$k failed verification; abort"; exit 1; }
log "VERIFY OK ($k)"
status_of() { $K kernels status "yuyizhu/biohub-fusion-$1" 2>&1 | tail -1 | grep -oE "Status\.[A-Z]+"; }

attempt=0; VER=""
if [[ "$2" == "--version" && -n "$3" ]]; then VER=$3; attempt=99; log "recovery mode: skip push, gate + submit version $VER"; fi
while (( attempt < 30 )); do
  attempt=$((attempt + 1))
  out=$($K kernels push -p "work/submit_fusion_$k" 2>&1 | tail -1); log "push $k (attempt $attempt): $out"
  if ! echo "$out" | grep -q "successfully pushed"; then log "push refused (quota?); retry in 1 h"; sleep 3600; continue; fi
  ver=$(echo "$out" | grep -oE "version [0-9]+" | grep -oE "[0-9]+"); t_push=$(date +%s)
  sleep 120
  while :; do
    s=$(status_of "$k"); t_now=$(date +%s); log "$k v$ver $s ($(( (t_now - t_push) / 60 )) min)"
    [[ "$s" =~ COMPLETE|ERROR|CANCEL ]] && break
    (( t_now - t_push > 8 * 3600 )) && { log "$k v$ver still $s after 8 h; giving up"; exit 1; }
    sleep 300
  done
  if [[ "$s" == "Status.COMPLETE" ]]; then VER=$ver; log "$k v$ver COMPLETE"; break; fi
  if (( t_now - t_push < 600 )); then log "$k v$ver $s within 10 min -> quota/session not available yet; retry in 1 h"; sleep 3600
  else log "$k v$ver $s after $(( (t_now - t_push) / 60 )) min -> real failure; NOT submitted"; exit 1; fi
done
[[ -n "$VER" ]] || { log "no completed version; NOT submitted"; exit 1; }

# GATE: the visible run's log must show all three of our guards ok and none failed, else do not spend the submission
OUT=work/run_k953_out_$k; rm -rf "$OUT"; mkdir -p "$OUT"
$K kernels output "yuyizhu/biohub-fusion-$k" -p "$OUT" > /dev/null 2>&1
LOGF=$(ls "$OUT"/*.log 2>/dev/null | head -1)
[[ -n "$LOGF" ]] || { log "no visible-run log downloaded; NOT submitted (check the kernel page by hand)"; exit 1; }
grep -oE "(J|M|C) guard: [^\"]{0,90}|DEADLINE: [^\"]{0,80}|M mitosis forks: [0-9]+ videos[^\"]{0,120}|J relink: [^\"]{0,100}" "$LOGF" | head -12
if grep -q "guard: FAILED" "$LOGF"; then log "a guard FAILED in the visible run; NOT submitted"; exit 1; fi
for tag in J M C; do grep -q "$tag guard: ok" "$LOGF" || { log "$tag guard ok line missing; NOT submitted"; exit 1; }; done
log "visible-run gate passed"

out=$($K competitions submit $C -k "yuyizhu/biohub-fusion-$k" -v "$VER" -f submission.csv -m "$MSG" 2>&1 | tail -1)
log "submit $k v$VER: $out"
sleep 60
$K competitions submissions $C 2>&1 | grep -E "^56" | head -3 | awk '{print $1, $2, $3}'
log "record the ref in docs/FINAL_CHECKLIST.md; the read lands ~10-13 h later (the dl9 hidden run is ~1.5 h longer than the public notebook's)"
