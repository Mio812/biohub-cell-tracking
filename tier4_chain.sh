set -u
cd /d/kaggle/Biohub
P=".venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
# 1. The split alone, decision gate unchanged at 0.70. Isolates whether feeding
#    the motion estimate more pairs helps, with nothing else moving.
$P scripts/run_track.py --tag v6a_split --out work/preds \
   --link-gate-ratio 0.70 --gate-pass0-ratio 1.5 > work/v6a.txt 2>&1
echo "=== v6a split done ==="
# 2. The prediction: with the motion estimate no longer starved, the decision
#    gate's optimum should move BELOW 0.70, and by more than the coupled scan
#    found -- every point in that scan was depressing the curve it searched.
$P scripts/run_track.py --tag v6b_split055 --out work/preds \
   --link-gate-ratio 0.55 --gate-pass0-ratio 1.5 > work/v6b.txt 2>&1
echo "=== v6b split+0.55 done ==="
# 3. null_cost swept, not point-estimated. d* said ~4.6um but carries two biases
#    that both push it small: it was measured under a wide gate, and the labelled
#    subset it uses is the cells an annotator could track cleanly, which are
#    better localised. The precedent is 0.87 -- also derived, also wrong.
for c in 4.0 6.0 8.0; do
  $P scripts/run_track.py --tag v6c_null$c --out work/preds \
     --link-gate-ratio 0.70 --gate-pass0-ratio 1.5 --null-cost-um $c > work/v6c_$c.txt 2>&1
  echo "=== null_cost $c done ==="
done
