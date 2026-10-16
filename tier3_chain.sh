set -u
cd /d/kaggle/Biohub
P=".venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
# Only 0.62, to confirm the turn. The segment slopes already fall 3.9x (pooled)
# and 4.4x (Q4) between 0.87->0.78 and 0.78->0.70, and a parabola through the
# three points puts the vertex at 0.711 / 0.715 -- inside the measured range, so
# interpolation. The next step down buys about +0.0002, under the paired
# resolution of 0.0014. Reading the derivative's sign without its magnitude is
# what made "the bottom is lower" look like a finding.
$P scripts/run_track.py --tag v5_r0.62 --out work/preds --link-gate-ratio 0.62 > work/v5_r0.62.txt 2>&1
echo "=== ratio 0.62 done ==="
$P scripts/run_track.py --tag v5_subvox --out work/preds --link-gate-ratio 0.70 --subvoxel > work/v5_subvox.txt 2>&1
echo "=== subvoxel done ==="
$P scripts/run_track.py --tag v5_null4 --out work/preds --link-gate-ratio 0.70 --null-cost-um 4.0 > work/v5_null4.txt 2>&1
echo "=== null cost done ==="
