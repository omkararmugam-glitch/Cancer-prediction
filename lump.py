"""Two-step breast reading: find the lump on the whole scan, zoom in, and judge benign vs malignant up close.

1. Finder: EfficientNet-B0 encoder + small U-Net decoder, trained on scans with expert lump outlines (BUS-BRA, BUS-UCLM).
2. Zoom models: EfficientNet-B0 on the square around the lump, trained on seven breast sources.
3. The whole-scan networks still decide "lump or normal"; benign vs malignant is the average (in log-odds) of the
   whole-scan and the zoomed-in opinion. The weight sits in models/breast.json under "zoom".
"""
from __future__ import annotations

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from config import MODELS

CONTEXT = 2.0  # the saved square is twice the lump size; each zoom model looks at a fixed central part of it


class Finder(nn.Module):
    def __init__(self, maps=1):
        super().__init__()
        self.enc = timm.create_model("efficientnet_b0", features_only=True)
        ch = self.enc.feature_info.channels(); c = ch[-1]; self.up = nn.ModuleList()
        for skip, o in zip(ch[-2::-1], (96, 64, 48, 32)):
            self.up.append(nn.Sequential(nn.Conv2d(c + skip, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                         nn.Conv2d(o, o, 3, padding=1, groups=o, bias=False), nn.Conv2d(o, o, 1, bias=False),
                                         nn.BatchNorm2d(o), nn.ReLU(True)))
            c = o
        self.head = nn.Conv2d(c, maps, 1)

    def forward(self, x):
        f = self.enc(x); y = f[-1]
        for u, k in zip(self.up, f[-2::-1]):
            y = u(torch.cat([F.interpolate(y, size=k.shape[-2:], mode="bilinear", align_corners=False), k], 1))
        return self.head(y)


def _norm(x):
    return ((x - 0.449) / 0.226).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)


def _box(p, w, h):
    """Centre, size and peak probability of the strongest blob, in original pixels."""
    peak = float(p.max()); lab, n = ndimage.label(p >= 0.5 * peak)
    best = max(range(1, n + 1), key=lambda i: p[lab == i].sum())
    ys, xs = np.where(lab == best); hh, ww = p.shape
    x0, x1, y0, y1 = xs.min() / ww * w, (xs.max() + 1) / ww * w, ys.min() / hh * h, (ys.max() + 1) / hh * h
    return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0, 0.12 * min(w, h)), peak


class Zoom:
    def __init__(self, spec):
        self.weight = spec["weight"]
        self.finder = Finder(); self.finder.load_state_dict(torch.load(MODELS / spec["finder"], map_location="cpu"))
        self.finder.eval().to(memory_format=torch.channels_last); self.nets = []
        for m in spec["members"]:
            net = timm.create_model(m.get("arch", "efficientnet_b0"), num_classes=2); net.load_state_dict(torch.load(MODELS / m["file"], map_location="cpu"))
            self.nets.append((net.eval().to(memory_format=torch.channels_last), m["view"]))

    @torch.no_grad()
    def read(self, imgs):
        """Probability of malignant for each scan, given that it shows a lump, and the lump boxes."""
        gray = [im.convert("L") for im in imgs]
        x = torch.from_numpy(np.stack([np.asarray(g.resize((256, 256), Image.BILINEAR)) for g in gray]))[:, None].float() / 255
        p = (self.finder(_norm(x)).sigmoid() + self.finder(_norm(x.flip(3))).sigmoid().flip(3)) / 2
        boxes = [_box(q, *g.size) for q, g in zip(p[:, 0].numpy(), gray)]
        crops = []
        for g, (cx, cy, s, _) in zip(gray, boxes):
            r = s * CONTEXT / 2
            crops.append(np.asarray(g.crop((round(cx - r), round(cy - r), round(cx + r), round(cy + r))).resize((320, 320), Image.BICUBIC)))
        c = torch.from_numpy(np.stack(crops))[:, None].float() / 255; out = []
        for net, view in self.nets:
            th = torch.tensor([[view, 0, 0], [0, view, 0]], dtype=torch.float32).expand(len(c), -1, -1)
            v = _norm(F.grid_sample(c, F.affine_grid(th, (len(c), 1, 224, 224), align_corners=False), align_corners=False))
            out.append((net(v) + net(v.flip(3))).div(2).softmax(1)[:, 1])
        return torch.stack(out).mean(0).numpy(), boxes

    def blend(self, full, mal):
        """full: (..., n_images, 3) whole-scan probabilities in the order Benign, Malignant, Normal."""
        logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1 - 1e-4))  # noqa: E731
        lump = full[..., 0] + full[..., 1]; own = full[..., 1] / np.maximum(lump, 1e-12)
        q = 1 / (1 + np.exp(-(self.weight * logit(mal) + (1 - self.weight) * logit(own))))
        return np.stack([lump * (1 - q), lump * q, full[..., 2]], -1)


class KidneyFinder:
    """Kidney CT: a finder that outlines kidney and tumour, trained on US patients with expert outlines (KiTS).
    Its tumour evidence is mixed (in log-odds) into the whole-slice network's tumour probability."""

    def __init__(self, spec):
        self.weight, self.bias, self.size = spec["weight"], spec["bias"], spec["img"]
        self.net = Finder(maps=2); self.net.load_state_dict(torch.load(MODELS / spec["finder"], map_location="cpu"))
        self.net.eval().to(memory_format=torch.channels_last)

    @torch.no_grad()
    def read(self, imgs):
        """Tumour evidence (mean of the 40 strongest pixels) for each slice; no boxes."""
        from common import BodyCrop
        z = self.size
        x = np.stack([np.asarray(BodyCrop()(im.convert("RGB")).convert("L").resize((z, z), Image.BILINEAR)) for im in imgs])
        x = torch.from_numpy(x)[:, None].float() / 255
        p = (self.net(_norm(x)).sigmoid() + self.net(_norm(x.flip(3))).sigmoid().flip(3)) / 2
        return p[:, 1].flatten(1).topk(40, 1).values.mean(1).numpy(), None

    def blend(self, full, evidence):
        """full: (..., n_images, 4) probabilities in the order Cyst, Normal, Stone, Tumor."""
        logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1 - 1e-4))  # noqa: E731
        t = full[..., 3]; q = 1 / (1 + np.exp(-((1 - self.weight) * logit(t) + self.weight * logit(evidence) + self.bias)))
        rest = full[..., :3] * ((1 - q) / np.clip(1 - t, 1e-6, 1))[..., None]
        return np.concatenate([rest, q[..., None]], -1)


def second_look(spec):
    """The second step named in a module's json under "zoom"."""
    return (KidneyFinder if spec.get("kind") == "kidney" else Zoom)(spec)
