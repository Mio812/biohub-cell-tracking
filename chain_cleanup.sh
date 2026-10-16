set -u
cd /d/kaggle/Biohub
ZIP=data/biohub-cell-tracking-during-development.zip
PY=.venv/Scripts/python.exe
LOG="C:/Users/Mio/AppData/Local/Temp/claude/D--kaggle-Biohub/f4b6bed8-d8cc-4fea-bfef-08e765d3e398/tasks/bbavsttig.output"

echo "waiting for the extract+EDA chain to finish..."
for i in $(seq 1 720); do
  if tr '\r' '\n' < "$LOG" 2>/dev/null | grep -q "=== CHAIN DONE ==="; then
    echo "chain finished"; break
  fi
  if tr '\r' '\n' < "$LOG" 2>/dev/null | grep -q "^FATAL"; then
    echo "ABORT: chain reported FATAL - keeping the zip"; exit 1
  fi
  sleep 30
done

if ! tr '\r' '\n' < "$LOG" 2>/dev/null | grep -q "=== CHAIN DONE ==="; then
  echo "ABORT: chain did not finish in time - keeping the zip"; exit 1
fi

# Only delete the source archive once the extracted data is provably usable:
# structure present AND a real frame decodes AND a GT graph loads.
echo "verifying extracted data before deleting the archive..."
PYTHONIOENCODING=utf-8 PYTHONUTF8=1 $PY - <<'PY' || { echo "ABORT: verification failed - keeping the zip"; exit 1; }
import sys
sys.path.insert(0, "src")
from pathlib import Path
import numpy as np
from biohub.data import list_samples, open_volume, read_frame, read_gt

tr = list_samples(Path("data/train"))
te = list_samples(Path("data/test"))
assert tr, "no train samples"
assert te, "no test samples"
gt = [s for s in tr if s.has_gt]
assert gt, "no train sample has a .geff"

s = gt[0]
arr = open_volume(s.zarr_path)
assert len(arr.shape) == 4, f"bad shape {arr.shape}"
f = read_frame(arr, 0)
assert f.size > 0 and np.isfinite(f).all(), "frame did not decode"
last = read_frame(arr, arr.shape[0] - 1)   # last chunk: catches truncated archives
assert last.size > 0, "last frame did not decode"
ids, tzyx, edges = read_gt(s.geff_path)
assert len(ids) > 0 and len(edges) > 0, "empty GT graph"

t = open_volume(te[0].zarr_path)
assert read_frame(t, t.shape[0] - 1).size > 0, "test frame did not decode"
print(f"VERIFIED: train={len(tr)} (gt={len(gt)}) test={len(te)} shape={tuple(arr.shape)} "
      f"gt_nodes={len(ids)} gt_edges={len(edges)}")
PY

SZ=$(ls -la "$ZIP" | awk '{printf "%.2f", $5/1e9}')
rm -f "$ZIP"
echo "deleted $ZIP (${SZ} GB reclaimed)"
df -h /d | tail -1
echo "=== CLEANUP DONE ==="
