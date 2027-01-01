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


def _logit(p):
    return np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))


def _vote(nets, v):
    """Average class probabilities of the small networks (one hidden layer) that weigh several opinions; fitted on validation patients."""
    out = 0
    for n in nets:
        h = np.maximum(((v - n["mean"]) / n["scale"]) @ np.array(n["w"][0]) + n["b"][0], 0) @ np.array(n["w"][1]) + n["b"][1]
        e = np.exp(h - h.max(-1, keepdims=True)); out = out + e / e.sum(-1, keepdims=True) / len(nets)
    return out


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


class KidneyZoom:
    """Kidney CT: find each kidney, zoom in, and judge it at full detail.

    1. Finder (round 12): outlines kidney and tumour on the whole slice at 320 px.
    2. Zoom network (outline.OutlineNet with three maps): normal / tumour / cyst for a square 1.7 times each kidney.
    3. A small network, fitted on validation patients, weighs the whole-slice opinion and the zoomed one (models/kidney.json)."""

    def __init__(self, spec):
        from outline import OutlineNet
        self.size = spec["img"]; self.nets = spec["combine"]
        self.net = Finder(maps=2); self.net.load_state_dict(torch.load(MODELS / spec["finder"], map_location="cpu"))
        self.zoom = OutlineNet(3, maps=3); self.zoom.load_state_dict(torch.load(MODELS / spec["zoom"], map_location="cpu"))
        self.net.eval().to(memory_format=torch.channels_last); self.zoom.eval().to(memory_format=torch.channels_last)

    @staticmethod
    def _boxes(k):
        """Centre and size (as fractions of the side) of the three largest kidney blobs."""
        lab, n = ndimage.label(ndimage.binary_closing(k, iterations=2)); area = np.bincount(lab.ravel())[1:]; out = []
        for i in np.argsort(-area)[:3]:
            if area[i] >= 0.0012 * k.size:
                y, x = np.where(lab == i + 1)
                out.append(((x.min() + x.max() + 1) / 2 / k.shape[1], (y.min() + y.max() + 1) / 2 / k.shape[0], max(np.ptp(x), np.ptp(y)) / k.shape[0]))
        return out

    def _judge(self, crops):
        """Per kidney: normal, tumour, cyst probability and the strength of the tumour and cyst outlines."""
        x = torch.from_numpy(np.stack(crops))[:, None].float() / 255
        th = torch.tensor([[0.85, 0, 0], [0, 0.85, 0]], dtype=torch.float32).expand(len(x), -1, -1)
        x = F.grid_sample(x, F.affine_grid(th, (len(x), 1, 224, 224), align_corners=False), align_corners=False); out = 0
        for v in (x, x.flip(3)):
            o, c = self.zoom.raw(_norm(v))
            out = out + torch.cat([c.softmax(1), o.sigmoid()[:, 1:].flatten(2).topk(40, 2).values.mean(2)], 1) / 2
        return out.numpy()

    @torch.no_grad()
    def read(self, imgs):
        """Nine numbers for each slice, used by blend; no boxes."""
        from common import BodyCrop
        z = self.size; full = [np.asarray(BodyCrop()(im.convert("RGB")).convert("L")) for im in imgs]
        x = torch.from_numpy(np.stack([np.asarray(Image.fromarray(g).resize((z, z), Image.BILINEAR)) for g in full]))[:, None].float() / 255
        p = self.net(_norm(x)).sigmoid(); tumour = p[:, 1].flatten(1).topk(40, 1).values.mean(1).numpy(); out = []
        for g, k, t in zip(full, (p[:, 0] > 0.5).numpy(), tumour):
            s = g.shape[0]; crops = []
            for cx, cy, d in self._boxes(k):
                r = max(d * 1.7, 0.16) * s / 2
                crops.append(np.asarray(Image.fromarray(g).crop((round(cx * s - r), round(cy * s - r), round(cx * s + r), round(cy * s + r)))
                                        .resize((256, 256), Image.BICUBIC)))
            top = self._judge(crops)[:, 1:].max(0) if crops else np.zeros(4)
            out.append(np.r_[top, len(crops), t])
        return np.stack(out), None

    def blend(self, full, seen):
        """full: (..., 4) whole-slice probabilities in the order Cyst, Normal, Stone, Tumor; seen: the numbers from read."""
        seen = np.broadcast_to(seen, (*full.shape[:-1], 6))
        return _vote(self.nets, np.concatenate([_logit(full), _logit(seen[..., :4]), seen[..., 4:5], _logit(seen[..., 5:])], -1))


class DisplayRouter:
    """Chest CT: hospitals save slices in a lung display or in a soft-tissue display (lungs black).

    A 24-bin histogram of the slice tells which one it is. Lung displays keep the answer of the module's own network, soft-tissue
    displays go to a second network that was trained on both. Fitted on training patients (tools/outline_training/lgroute.py)."""

    def __init__(self, spec):
        from common import build_model, make_eval_tf
        self.net = build_model(spec["classes"], arch="outline1"); self.net.load_state_dict(torch.load(MODELS / spec["soft"], map_location="cpu"))
        self.net.eval().to(memory_format=torch.channels_last); self.tf = make_eval_tf(spec["img"], "body"); self.size = spec["img"]
        self.coef = np.array(spec["coef"]); self.intercept = spec["intercept"]

    def _soft(self, im):
        """Probability that the slice is saved in a soft-tissue display."""
        from common import BodyCrop
        g = np.asarray(BodyCrop()(im.convert("RGB")).convert("L").resize((self.size, self.size), Image.BILINEAR))
        k = round(self.size * 0.1); c = g[k:self.size - k, k:self.size - k]
        h = np.sqrt(np.bincount(c.ravel() // 11, minlength=24) / c.size)
        return 1 / (1 + np.exp(-(h @ self.coef + self.intercept)))

    @torch.no_grad()
    def read(self, imgs):
        """For each slice: share given to the second network, and that network's class probabilities; no boxes."""
        w = np.array([self._soft(im) for im in imgs])
        p = self.net(torch.stack([self.tf(im.convert("RGB")) for im in imgs]).to(memory_format=torch.channels_last)).softmax(1).numpy()
        return np.c_[w, p], None

    def blend(self, full, seen):
        return (1 - seen[..., :1]) * full + seen[..., :1] * seen[..., 1:]

    def view(self, seen):
        """The network whose tumour map the app should show, or None for the module's own."""
        return (self.net, self.tf) if seen[0] > 0.5 else None


def lung_boxes(g):
    """Centre and size (fractions of the side) of a square round each lung in a body-cropped grey slice. Each box is widened with the
    mirror image of the other one, so that a tumour which hides part of a lung stays inside."""
    a = np.asarray(Image.fromarray(g).resize((192, 192), Image.BILINEAR)).astype("float32")
    h = np.bincount(a.astype("uint8").ravel(), minlength=256).astype(float); c, mu = h.cumsum(), (h * np.arange(256)).cumsum(); w = c / c[-1]
    b = ndimage.binary_closing(a > np.argmax((mu[-1] / c[-1] * w - mu / c[-1]) ** 2 / (w * (1 - w) + 1e-9)), iterations=2)  # Otsu threshold
    air = ndimage.binary_opening(ndimage.binary_fill_holes(b) & ~b, iterations=2); o = [None, None]
    for side in (0, 1):
        k = np.zeros_like(air); k[:, 96 * side:96 * side + 96] = air[:, 96 * side:96 * side + 96]
        if k.sum() > 250:
            y, x = np.where(k); y0, y1 = np.percentile(y, [1, 99]); x0, x1 = np.percentile(x, [1, 99]); o[side] = [x0, y0, x1, y1]
    mirror = lambda q: [191 - q[2], q[1], 191 - q[0], q[3]]  # noqa: E731
    if o[0] is None and o[1] is None:
        o = [[18, 30, 94, 150], [97, 30, 173, 150]]
    o = [mirror(o[1]) if o[0] is None else o[0], mirror(o[0]) if o[1] is None else o[1]]
    both = [[min(p, q) if i < 2 else max(p, q) for i, (p, q) in enumerate(zip(s, mirror(r)))] for s, r in ((o[0], o[1]), (o[1], o[0]))]
    return [((q[0] + q[2] + 1) / 384, (q[1] + q[3] + 1) / 384, min(0.72, max(0.3, 1.12 * max(q[2] - q[0], q[3] - q[1]) / 192))) for q in both]


class LungZoom(DisplayRouter):
    """Chest CT, third step: cut out each lung at full detail, so that a small tumour covers several times more pixels.

    The zoom network (outline.OutlineNet with one map) says tumour yes/no for each lung and outlines it. Its opinion moves the cancer
    probability only (average in log-odds, share chosen on validation, tools/outline_training/lzmix.py); benign vs normal stays with
    the whole-slice networks, because the zoom network never learned that difference."""
    VIEW = 0.92

    def __init__(self, spec):
        from outline import OutlineNet
        super().__init__(spec); self.share = spec["share"]
        self.zoom = OutlineNet(2, maps=1); self.zoom.load_state_dict(torch.load(MODELS / spec["zoom"], map_location="cpu")); self.zoom.eval().to(memory_format=torch.channels_last)

    def _lungs(self, im, flip=True):
        """Boxes, tumour probability and outline (128 x 128) of both lungs."""
        from common import BodyCrop
        g = np.asarray(BodyCrop()(im.convert("RGB")).convert("L")); s = g.shape[0]; boxes = lung_boxes(g); crops = []
        for cx, cy, d in boxes:
            r = d * s / 2
            crops.append(np.asarray(Image.fromarray(g).crop((round(cx * s - r), round(cy * s - r), round(cx * s + r), round(cy * s + r))).resize((300, 300), Image.BICUBIC)))
        x = torch.from_numpy(np.stack(crops))[:, None].float() / 255; th = torch.tensor([[self.VIEW, 0, 0], [0, self.VIEW, 0]]).expand(2, -1, -1)
        x = F.grid_sample(x, F.affine_grid(th, (2, 1, 256, 256), align_corners=False), align_corners=False); p = m = 0; views = (x, x.flip(3)) if flip else (x,)
        for k, v in enumerate(views):
            o, c = self.zoom.raw(_norm(v)); o = o.sigmoid()
            p = p + c.softmax(1)[:, 1] / len(views); m = m + (o.flip(3) if k else o)[:, 0] / len(views)
        return boxes, p.numpy(), m.numpy()

    @torch.no_grad()
    def read(self, imgs):
        """The router's four numbers plus the tumour probability of the more suspicious lung; no boxes."""
        return np.c_[super().read(imgs)[0], [self._lungs(im)[1].max() for im in imgs]], None

    def blend(self, full, seen):
        """full: (..., 3) whole-slice probabilities in the order Benign, Malignant, Normal."""
        q = super().blend(full, seen[..., :4]); r = 1 / (1 + np.exp(-((1 - self.share) * _logit(q[..., 1]) + self.share * _logit(seen[..., 4]))))
        rest = q[..., [0, 2]] / np.maximum(q[..., [0, 2]].sum(-1, keepdims=True), 1e-12) * (1 - r)[..., None]
        return np.stack([rest[..., 0], r, rest[..., 1]], -1)

    @torch.no_grad()
    def spots(self, im, seen, whole):
        """Tumour map for the app: the whole-slice map, with the detailed outline of each lung laid over it where the zoom network sees tumour."""
        boxes, p, m = self._lungs(im); n = whole.shape[0]; out = whole.copy()
        for (cx, cy, d), q, o in zip(boxes, p, m):
            r = max(2, round(self.VIEW * d * n)); a = np.asarray(Image.fromarray((o * q).astype("float32")).resize((r, r), Image.BILINEAR)); x0, y0 = round(cx * n - r / 2), round(cy * n - r / 2)
            xa, xb, ya, yb = max(0, x0), min(n, x0 + r), max(0, y0), min(n, y0 + r)
            out[ya:yb, xa:xb] = np.maximum(out[ya:yb, xa:xb], a[ya - y0:yb - y0, xa - x0:xb - x0])
        return out


class TissuePair:
    """Lung tissue: a pathology network (Kaiko ViT-S/8, frozen, plus our linear head) votes next to the module's own network.

    The share of its vote was chosen on validation tiles (tools/tissue_second_network.py). Weights: licenses/KAIKO_LICENSE.txt."""

    def __init__(self, spec):
        d = torch.load(MODELS / spec["file"], map_location="cpu"); self.share = spec["share"]
        self.net = timm.create_model(spec["arch"], num_classes=0); self.net.load_state_dict({k: v.float() for k, v in d["net"].items()}); self.net.eval()
        self.mean, self.scale, self.coef, self.intercept = (d[k] for k in ("mean", "scale", "coef", "intercept"))

    @torch.no_grad()
    def read(self, imgs):
        """The second network's class probabilities; no boxes."""
        x = torch.from_numpy(np.stack([np.asarray(im.convert("RGB").resize((224, 224), Image.BICUBIC)) for im in imgs])).permute(0, 3, 1, 2)
        t = self.net.forward_features((x.float() / 255 - 0.5) / 0.5); f = torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)
        return ((f - self.mean) / self.scale @ self.coef.T + self.intercept).softmax(1).numpy(), None

    def blend(self, full, seen):
        return (1 - self.share) * full + self.share * seen


def second_look(spec):
    """The second step named in a module's json under "zoom"."""
    return {"kidney": KidneyZoom, "lung": DisplayRouter, "lungzoom": LungZoom, "tissue": TissuePair}.get(spec.get("kind"), Zoom)(spec)
