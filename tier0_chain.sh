set -u
cd /d/kaggle/Biohub
P=".venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
# 1. filter_short_tracks first: it is also the gate on the self-supervised route.
#    Temporal persistence is the only label-free signal available -- GT labels 0.6%
#    of cells, so an unmatched detection is not a negative and a random patch in
#    dense tissue is full of cells. If persistence cannot separate signal from
#    noise at Q4, self-supervision dies there too and learned features are left
#    with a supervised setting that has no negatives.
$P scripts/run_track.py --tag v3a_span3 --out work/preds --min-track-span 3 > work/v3a.txt 2>&1
echo "=== v3a done ==="
$P scripts/run_track.py --tag v3b_subvox --out work/preds --subvoxel > work/v3b.txt 2>&1
echo "=== v3b done ==="
$P scripts/run_track.py --tag v3c_null4 --out work/preds --null-cost-um 4.0 > work/v3c.txt 2>&1
echo "=== v3c done ==="
