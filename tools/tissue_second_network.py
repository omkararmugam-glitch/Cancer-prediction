"""Lung tissue: add a pathology network (Kaiko ViT-S/8, 22 M weights, pre-trained by Kaiko.ai on TCGA slides) next to ours.

Its weights stay frozen; only a linear head is fitted, on our training tiles. Head strength and the share of its vote are chosen
on validation tiles (mean accuracy over the hospitals). Writes models/lung_histo_kaiko.pt (half precision) and the "zoom" entry of
models/lung_histo.json. Licence of the weights: licenses/KAIKO_LICENSE.txt (free for non-commercial use).

usage: python tools/tissue_second_network.py FEATURES.npz MODEL.safetensors
FEATURES.npz holds train/val/test features (class token + mean patch token) with *_y labels and *_src sources.
"""
import json
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evalkit import MODELS, meta, split_rows


def by_hospital(p, y, src):
    return float(np.mean([(p.argmax(1) == y)[src == s].mean() for s in np.unique(src)]))


def main(features, weights):
    z = np.load(features); own = np.load(MODELS / "lung_histo_eval.npz"); m = meta("lung_histo")
    assert not m.get("zoom"), "lung_histo_eval.npz already holds the blended answers: remove the zoom entry and re-score the module first"
    for s in ("val", "test"):
        assert [p for p, _ in split_rows("lung_histo", s)] == list(z[f"{s}_f"])
    n = {}
    for k in zip(z["train_src"], z["train_y"]):
        n[k] = n.get(k, 0) + 1
    w = np.array([n[k] ** -0.5 for k in zip(z["train_src"], z["train_y"])]); sc = StandardScaler().fit(z["train"])
    fits = [LogisticRegression(C=c, max_iter=3000).fit(sc.transform(z["train"]), z["train_y"], sample_weight=w / w.mean()) for c in (1e-4, 1e-3, 1e-2, 1e-1)]
    head = max(fits, key=lambda h: by_hospital(h.predict_proba(sc.transform(z["val"])), z["val_y"], z["val_src"]))
    P = {s: head.predict_proba(sc.transform(z[s])) for s in ("val", "test")}; O = {s: own[f"{s}_members"].mean(0) for s in P}
    mix = {v: round(by_hospital((1 - v) * O["val"] + v * P["val"], z["val_y"], z["val_src"]), 4) for v in (0.0, 0.25, 0.5, 0.75, 1.0)}
    v = max(mix, key=mix.get); print("head C", head.C, "| validation, mean over hospitals, by share of the second network:", mix, "-> share", v)
    for s in P:
        for name, p in (("ours", O[s]), ("second", P[s]), ("together", (1 - v) * O[s] + v * P[s])):
            r = p.argmax(1) == z[f"{s}_y"]
            print(f"{s:5s} {name:9s} {r.mean():.4f}", {str(a): round(float(r[z[f'{s}_src'] == a].mean()), 3) for a in np.unique(z[f"{s}_src"])})
    sd = {k: t.half() for k, t in load_file(weights).items()}
    torch.save({"net": sd, "mean": torch.tensor(sc.mean_).float(), "scale": torch.tensor(sc.scale_).float(),
                "coef": torch.tensor(head.coef_).float(), "intercept": torch.tensor(head.intercept_).float()}, MODELS / "lung_histo_kaiko.pt")
    m["zoom"] = {"kind": "tissue", "file": "lung_histo_kaiko.pt", "arch": "vit_small_patch8_224", "share": v}
    (MODELS / "lung_histo.json").write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
