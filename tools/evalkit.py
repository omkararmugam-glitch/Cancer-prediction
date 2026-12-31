"""Shared helpers for the evaluation tools: load a module's final model(s) and score image lists."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import build_model, make_eval_tf  # noqa: E402
from config import DATA, MODELS, MODULES, SPLITS  # noqa: E402

torch.set_num_threads(4)


def meta(key):
    return json.loads((MODELS / f"{key}.json").read_text())


class Members(list):
    """The networks of a module; .zoom holds the lump finder and zoom models (breast only, see lump.py)."""
    zoom = None


def members(key, m=None):
    m = m or meta(key)
    specs = m.get("members") or [{"file": f"{key}.pt", "arch": m.get("arch", "efficientnet_b0"), "img": m.get("img") or 224}]
    out = Members()
    if m.get("zoom"):
        from lump import second_look
        out.zoom = second_look(m["zoom"])
    for s in specs:
        net = build_model(len(m["classes"]), arch=s["arch"])
        net.load_state_dict(torch.load(MODELS / s["file"], map_location="cpu"))
        out.append((net.eval().to(memory_format=torch.channels_last), make_eval_tf(s.get("img") or 224, s.get("prep"))))
    return out


def split_rows(key, split):
    return [(r["path"], int(r["label"])) for r in csv.DictReader(open(SPLITS / f"{key}_{split}.csv"))]


def load_image(p, root=DATA):
    p = Path(p)
    return Image.open(p if p.is_absolute() else root / p).convert("RGB")


@torch.no_grad()
def member_probs(mems, paths, root=DATA, bs=32):
    """(n_members, n_images, n_classes) softmax probabilities, no TTA."""
    out = [[] for _ in mems]; zoom = getattr(mems, "zoom", None); mal = []
    for i in range(0, len(paths), bs):
        imgs = [load_image(p, root) for p in paths[i:i + bs]]
        for k, (net, tf) in enumerate(mems):
            x = torch.stack([tf(im) for im in imgs]).to(memory_format=torch.channels_last)
            out[k].append(net(x).softmax(1))
        if zoom:
            mal.append(zoom.read(imgs)[0])
    P = np.stack([torch.cat(o).numpy() for o in out])
    return zoom.blend(P, np.concatenate(mal)) if zoom else P


def positives(key, m=None):
    m = m or meta(key)
    return [m["classes"].index(c) for c in m["positive"]]
