"""Frozen features of the Kaiko ViT-S/8 pathology network for the lung tissue tiles (input of tissue_second_network.py).

usage: python tools/tissue_features.py MODEL_DIR OUT.npz     (MODEL_DIR: config.json + model.safetensors from Hugging Face,
1aurent/vit_small_patch8_224.kaiko_ai_towards_large_pathology_fms; licence in licenses/KAIKO_LICENSE.txt)
Training tiles: at most 300 per hospital and class (900 for TCGA). About 0.1 s per tile on four CPU cores.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file

from evalkit import DATA, split_rows


def main(folder, out):
    net = timm.create_model(json.load(open(f"{folder}/config.json"))["architecture"], num_classes=0)
    net.load_state_dict(load_file(f"{folder}/model.safetensors")); net.eval(); rng = np.random.RandomState(0); res = {}
    tile = lambda p: np.asarray(Image.open(DATA / p).convert("RGB").resize((224, 224), Image.BICUBIC))  # noqa: E731
    for s in ("train", "val", "test"):
        rows = split_rows("lung_histo", s); src = np.array([p.split("/")[0] for p, _ in rows]); y = np.array([c for _, c in rows]); k = np.arange(len(rows))
        if s == "train":
            k = np.concatenate([rng.permutation(np.flatnonzero((src == a) & (y == c)))[:900 if a == "tcga_raw" else 300] for a in np.unique(src) for c in range(3)])
        f = []
        with ThreadPoolExecutor(4) as ex, torch.inference_mode():
            for i in range(0, len(k), 32):
                x = torch.from_numpy(np.stack(list(ex.map(tile, [rows[j][0] for j in k[i:i + 32]])))).permute(0, 3, 1, 2).float() / 255
                t = net.forward_features((x - 0.5) / 0.5); f.append(torch.cat([t[:, 0], t[:, 1:].mean(1)], 1).numpy())
        res.update({s: np.concatenate(f), f"{s}_y": y[k], f"{s}_src": src[k], f"{s}_f": np.array([rows[j][0] for j in k])}); print(s, len(k), flush=True)
    np.savez(out, **res)


if __name__ == "__main__":
    main(*sys.argv[1:])
