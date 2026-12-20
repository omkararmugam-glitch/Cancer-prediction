"""Frozen 'foundation' features: Google's ViT-B/16 pretrained on ImageNet-21k (14M images; AugReg, Steiner et al. 2022;
weights from storage.googleapis.com/vit_models, Apache-2.0), loaded into timm. Caches 768-d features per image.

usage: [FM=b16|s16|ti16] python tools/fm_features.py breast|skin [EXTRA_ROOT:dir ...]   -> ../work/fm/{key}_{split}.npz
"""
import sys
from pathlib import Path
import numpy as np, timm, torch
from PIL import Image
from torchvision import transforms as T
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA, SPLITS  # noqa: E402
import csv

W = Path(__file__).resolve().parents[2] / "fm"
import os
FM = os.environ.get("FM", "b16")  # b16 (86M params), s16 (22M) or ti16 (5.7M)
ARCH = {"b16": "vit_base_patch16_224", "s16": "vit_small_patch16_224", "ti16": "vit_tiny_patch16_224"}[FM]
OUT = Path(__file__).resolve().parents[2] / "work" / ("fm" if FM == "b16" else f"fm_{FM}")
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])


def model():
    m = timm.create_model(ARCH, pretrained=False, num_classes=0)
    m.load_state_dict(torch.load(W / f"vit_{FM}_i21k.pt", map_location="cpu")); return m.eval()


@torch.no_grad()
def feats(m, paths, flip=True):
    out = []
    for i in range(0, len(paths), 32):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + 32]]
        x = torch.stack([TF(im) for im in ims]); f = m(x)
        if flip: f = (f + m(torch.flip(x, dims=[3]))) / 2
        out.append(f.numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    key = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True); m = model()
    for s in ("train", "val", "test"):
        f = OUT / f"{key}_{s}.npz"
        if f.exists(): continue
        rows = list(csv.DictReader(open(SPLITS / f"{key}_{s}.csv")))
        np.savez(f, X=feats(m, [DATA / r["path"] for r in rows]), y=np.array([int(r["label"]) for r in rows]),
                 paths=np.array([r["path"] for r in rows])); print(key, s, len(rows), flush=True)
    for arg in sys.argv[2:]:  # name=dir:label,dir:label ...  (label = class index)
        name, spec = arg.split("=", 1); paths, y = [], []
        for part in spec.split(","):
            d, lab = part.rsplit(":", 1)
            fs = sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif"})
            paths += fs; y += [int(lab)] * len(fs)
        np.savez(OUT / f"{key}_ext_{name}.npz", X=feats(m, paths), y=np.array(y), paths=np.array([str(p) for p in paths]))
        print(key, name, len(paths), flush=True)
