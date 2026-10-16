set -u
cd /d/kaggle/Biohub
P=".venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
# Coefficient flatness first. 0.87 came from one ratio measured on three Q4
# samples, then validated on the same axis. If the response is peaked rather than
# a plateau, we have replaced an absolute constant with a fitted one -- exactly
# the exposure the adaptive gate was meant to remove, relocated.
for r in 0.70 0.78 0.95; do
  $P scripts/run_track.py --tag v4a_r$r --out work/preds --link-gate-ratio $r > work/v4a_r$r.txt 2>&1
  echo "=== ratio $r done ==="
done
$P scripts/run_track.py --tag v4b_subvox --out work/preds --subvoxel > work/v4b.txt 2>&1
echo "=== v4b subvoxel done ==="
$P scripts/run_track.py --tag v4c_null4 --out work/preds --null-cost-um 4.0 > work/v4c.txt 2>&1
echo "=== v4c null cost done ==="
