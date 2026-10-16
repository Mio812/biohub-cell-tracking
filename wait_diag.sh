set -u
cd /d/kaggle/Biohub
export PYTHONIOENCODING=utf-8
for i in $(seq 1 60); do
  st=$(kaggle kernels status yuyizhu/biohub-env-diag 2>&1 | tr -d '\r')
  echo "[$((i*20))s] $st"
  case "$st" in
    *complete*|*error*|*cancel*) break;;
  esac
  sleep 20
done
mkdir -p work/kernel_log
kaggle kernels output yuyizhu/biohub-env-diag -p work/kernel_log 2>&1 | tail -2
echo "=== DIAG LOG ==="
.venv/Scripts/python.exe -c "
import json,glob
f=[x for x in glob.glob('work/kernel_log/*env-diag*')][0]
d=json.load(open(f,encoding='utf-8'))
for e in d:
    s=str(e.get('data',''))
    if s.strip(): print(s, end='' if s.endswith(chr(10)) else chr(10))
"
echo "=== DIAG DONE ==="
