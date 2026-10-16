set -u
cd /d/kaggle/Biohub
ZIP=data/biohub-cell-tracking-during-development.zip
PY=.venv/Scripts/python.exe

echo "=== [1/4] waiting for download to complete ==="
# A zip's End-of-Central-Directory record only exists once the file is whole,
# so is_zipfile() is a definitive completeness test, not a heuristic.
for i in $(seq 1 480); do
  if $PY -c "import zipfile,sys;sys.exit(0 if zipfile.is_zipfile('$ZIP') else 1)" 2>/dev/null; then
    echo "download complete after ~$((i*30))s: $(ls -la $ZIP | awk '{printf \"%.2f GB\", $5/1e9}')"
    break
  fi
  sleep 30
done
if ! $PY -c "import zipfile,sys;sys.exit(0 if zipfile.is_zipfile('$ZIP') else 1)" 2>/dev/null; then
  echo "FATAL: zip still incomplete after waiting"; exit 1
fi

echo "=== [2/4] extracting ==="
t0=$(date +%s)
/c/Windows/System32/tar.exe -xf "$ZIP" -C data/ || { echo "FATAL: extraction failed"; exit 1; }
echo "extracted in $(( $(date +%s) - t0 ))s"

echo "=== [3/4] layout ==="
ls data/ | head
for d in train test; do
  if [ -d "data/$d" ]; then
    echo "  data/$d: $(ls data/$d | grep -c '\.zarr$') zarr, $(ls data/$d | grep -c '\.geff$') geff"
  fi
done
du -sh data/train data/test 2>/dev/null

echo "=== [4/4] EDA ==="
PYTHONIOENCODING=utf-8 PYTHONUTF8=1 $PY scripts/eda.py --max-samples 12 2>&1
echo "=== CHAIN DONE ==="
