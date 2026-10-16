#!/usr/bin/env python
"""Build T: a third seed of the stack's UNet + node-transformer, averaged into the SECONDARY slot of
the dual-seed consensus (D78). The notebook's runtime patches see one secondary model; the wrapper
concatenates the two feature maps on the channel axis (so the edge-feature TTA's tensor ops apply
unchanged) and averages detection / edge logits after the same mean-scale alignment the patch uses.

    python scripts/build_fusion_t.py --base c-j-e-nosym --weights-dataset yuyizhu/biohub-seed3-v1
        -> work/submit_fusion_t-c-j-e-nosym

Cell 4 (the runtime-patch cell) gets the tertiary patch appended just before the prediction launch;
cell 0 (config) gets the BIOHUB_TERTIARY_WEIGHTS resolver line; the weights dataset is attached.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

T_PATCH = r'''
# ---- T: third seed averaged into the secondary slot (D78) --------------------------------------
_t_ps = REPO_DIR / "scripts" / "predict_unet_transformer.py"
_t_s = _t_ps.read_text()
_t_class = """
class _SeedEnsemble(torch.nn.Module):
    \"\"\"Two same-architecture seeds acting as ONE secondary model (D78).\"\"\"

    def __init__(self, first, second, w_second=0.5):
        super().__init__()
        self.first = first
        self.second = second
        self._c = int(first.unet_out_channels)
        self._w = float(w_second)

    def encode(self, imgs):
        ua, da = self.first.encode(imgs)
        ub, db = self.second.encode(imgs)
        det = []
        for pa, pb in zip(da, db):
            ma, mb = pa.mean(), pb.mean()
            sa = pa.float().std(unbiased=False).clamp_min(1e-4)
            sb = pb.float().std(unbiased=False).clamp_min(1e-4)
            pb_aligned = (pb - mb) * (sa / sb).clamp(0.5, 2.0) + ma
            det.append((1.0 - self._w) * pa + self._w * pb_aligned)
        return torch.cat([ua, ub], dim=2), det

    def _index_features(self, feat_maps, coords, mask):
        return self.first._index_features(feat_maps, coords, mask)

    def predict_edges(self, fs, ft, cs, ct, ps, pt, ms, mt):
        c = self._c
        la = self.first.predict_edges(fs[..., :c], ft[..., :c], cs, ct, ps, pt, ms, mt)
        lb = self.second.predict_edges(fs[..., c:], ft[..., c:], cs, ct, ps, pt, ms, mt)
        ca = la.mean(dim=1, keepdim=True)
        sa = la.float().std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
        cb = lb.mean(dim=1, keepdim=True)
        sb = lb.float().std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
        lb_aligned = (lb - cb) * (sa / sb).clamp(0.5, 2.0) + ca
        return (1.0 - self._w) * la + self._w * lb_aligned


def load_model(
"""
_t_anchor_def = "\ndef load_model(\n"
if _t_s.count(_t_anchor_def) != 1:
    raise RuntimeError("T patch: load_model anchor not unique: %d" % _t_s.count(_t_anchor_def))
_t_s = _t_s.replace(_t_anchor_def, _t_class, 1)
_t_load_old = """        secondary_model, secondary_window_size, secondary_downsample = load_model(
            Path(secondary_weights_text), device,
        )
"""
_t_load_new = _t_load_old + """        _tertiary_text = os.environ.get("BIOHUB_TERTIARY_WEIGHTS", "").strip()
        if _tertiary_text:
            _tertiary_model, _t_ws, _t_ds = load_model(Path(_tertiary_text), device)
            if (_t_ws, _t_ds) != (secondary_window_size, secondary_downsample):
                raise ValueError("Tertiary model grid differs from the secondary")
            _t_w = float(os.environ.get("BIOHUB_TERTIARY_WEIGHT", "0.5"))
            if not 0.0 < _t_w <= 0.5:
                raise ValueError("BIOHUB_TERTIARY_WEIGHT must be in (0, 0.5]")
            secondary_model = _SeedEnsemble(secondary_model, _tertiary_model, _t_w)
            print(f"Tertiary model: {_tertiary_text} | weight {_t_w:.2f} inside the secondary slot (D78)", flush=True)
"""
if _t_s.count(_t_load_old) != 1:
    raise RuntimeError("T patch: secondary load anchor not unique: %d" % _t_s.count(_t_load_old))
_t_s = _t_s.replace(_t_load_old, _t_load_new, 1)
compile(_t_s, str(_t_ps), "exec")
_t_ps.write_text(_t_s)
if not os.environ.get("BIOHUB_TERTIARY_WEIGHTS", "").strip():
    raise RuntimeError("T patch: BIOHUB_TERTIARY_WEIGHTS is empty")
if not Path(os.environ["BIOHUB_TERTIARY_WEIGHTS"]).exists():
    raise RuntimeError("T patch: tertiary weights not found at " + os.environ["BIOHUB_TERTIARY_WEIGHTS"])
print("T patch applied: tertiary seed", os.environ["BIOHUB_TERTIARY_WEIGHTS"], flush=True)
'''


def env_line(dataset: str) -> str:
    slug = dataset.split("/")[-1]
    return (f'os.environ["BIOHUB_TERTIARY_WEIGHTS"] = next((p for p in ["/kaggle/input/datasets/{dataset}/edge_predictor_best.pth", '
            f'"/kaggle/input/{slug}/edge_predictor_best.pth"] if os.path.exists(p)), "")\n')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="c-j-e-nosym")
    ap.add_argument("--weights-dataset", default="yuyizhu/biohub-seed3-v1")
    args = ap.parse_args()
    src_dir = ROOT / f"work/submit_fusion_{args.base}"
    nb = json.loads((src_dir / f"biohub-fusion-{args.base}.ipynb").read_text(encoding="utf-8"))
    c0 = "".join(nb["cells"][0]["source"])
    if "import os" not in c0.split("\n", 5)[0] and "import os" not in c0:
        raise SystemExit("config cell has no os import")
    nb["cells"][0]["source"] = (c0.rstrip("\n") + "\n" + env_line(args.weights_dataset)).splitlines(keepends=True)
    c4 = "".join(nb["cells"][4]["source"])
    anchor = "\ndef list_test_stems() -> list[str]:"
    if c4.count(anchor) != 1:
        raise SystemExit("cell 4 anchor not unique")
    nb["cells"][4]["source"] = c4.replace(anchor, T_PATCH + anchor, 1).splitlines(keepends=True)
    name = f"t-{args.base}"
    out_dir = ROOT / f"work/submit_fusion_{name}"; out_dir.mkdir(exist_ok=True)
    (out_dir / f"biohub-fusion-{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = f"yuyizhu/biohub-fusion-{name}"; meta["title"] = f"Biohub fusion {name}"; meta["code_file"] = f"biohub-fusion-{name}.ipynb"
    if args.weights_dataset not in meta["dataset_sources"]: meta["dataset_sources"].append(args.weights_dataset)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {out_dir.relative_to(ROOT)} (cell 0 + env line, cell 4 + T patch, dataset {args.weights_dataset})")


if __name__ == "__main__":
    main()
