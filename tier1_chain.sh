set -u
cd /d/kaggle/Biohub
P=".venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
# Adaptive link gate first: measured Q4 +0.0204 on 12 samples, the largest single
# item on the private-LB floor, and a linking fix upstream of what sub-voxel and
# c_null address. Baseline now includes min_track_span=3.
$P scripts/run_track.py --tag v4a_gate087 --out work/preds --link-gate-ratio 0.87 > work/v4a.txt 2>&1
echo "=== v4a adaptive gate done ==="
$P scripts/run_track.py --tag v4b_subvox --out work/preds --subvoxel > work/v4b.txt 2>&1
echo "=== v4b subvoxel done ==="
$P scripts/run_track.py --tag v4c_null4 --out work/preds --null-cost-um 4.0 > work/v4c.txt 2>&1
echo "=== v4c null cost done ==="
