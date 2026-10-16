set -e
cd /d/kaggle/Biohub
uv venv --python 3.12 .venv
export VIRTUAL_ENV=/d/kaggle/Biohub/.venv
echo "=== installing torch cu128 ==="
uv pip install --python .venv "torch>=2.9.1" torchvision --index-url https://download.pytorch.org/whl/cu128
echo "=== installing scorer package + deps ==="
uv pip install --python .venv -e external/scorer
echo "=== extras ==="
uv pip install --python .venv scikit-image pandas polars networkx matplotlib tqdm numcodecs kaggle ipykernel
echo "=== verify ==="
.venv/Scripts/python.exe -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
.venv/Scripts/python.exe -c "import zarr,tracksdata;print('zarr',zarr.__version__)"
echo "SETUP OK"
