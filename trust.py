"""Trust layer for the app: calibrated probabilities, "not sure" answers, the wrong-image gate and the
similar-cases panel. Everything here is fitted offline by the scripts in tools/ (validation data only)."""
from __future__ import annotations

import io
import json

import numpy as np
import timm
import torch
from PIL import Image

from common import make_eval_tf
from config import MODELS


def scale(p, T):
    """Temperature scaling of probabilities (same maths as tools/calibrate.py)."""
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def decide(member_probs: np.ndarray, meta: dict):
    """member_probs: (n_members, n_classes). Returns calibrated probs, whether the model should say
    "not sure", and the reason."""
    cal = meta.get("calibration", {})
    p = member_probs.mean(0)
    if any(cal.get("class_bias", [])):  # rare-class boost chosen on validation (tools/calibrate.py)
        p = p * np.exp(np.array(cal["class_bias"])); p = p / p.sum()
    p = scale(p, cal.get("temperature", 1.0))
    reasons = []
    if p.max() < cal.get("abstain_below", 0.0):
        reasons.append(f"confidence {p.max():.0%} is below the {cal['abstain_below']:.0%} cut-off")
    if cal.get("abstain_if_members_disagree") and len(set(member_probs.argmax(1))) > 1:
        reasons.append("the two networks in the ensemble disagree")
    return p, bool(reasons), " and ".join(reasons)


def json_or_empty(name):
    f = MODELS / name
    return json.loads(f.read_text()) if f.exists() else {}


class Gate:
    """Is this the kind of image the module was trained on? See tools/build_gate.py."""

    def __init__(self):
        g = np.load(MODELS / "gate.npz")
        self.__dict__.update({k: g[k] for k in g.files})
        self.keys = [str(k) for k in self.keys]
        self.net = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        sd = torch.load(MODELS / "imagenet_b0.pt", map_location="cpu")
        self.net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
        self.net.eval(); self.tf = make_eval_tf(224)

    @torch.no_grad()
    def check(self, img: Image.Image) -> dict:
        z = (self.net(self.tf(img).unsqueeze(0)).numpy()[0] - self.mu) / self.sd
        logits = self.coef @ z + self.intercept
        pr = np.exp(logits - logits.max()); pr /= pr.sum()
        d = np.sqrt(min(float((z - m) @ self.prec @ (z - m)) for m in self.means))
        k = int(pr.argmax())
        return {"module": self.keys[k], "module_prob": float(pr[k]), "distance": float(d), "cutoff": float(self.cut),
                "unfamiliar": bool(d > float(self.cut))}


class Cases:
    """Nearest training cases in the model's own feature space. See tools/build_cases.py."""

    def __init__(self, key):
        z = np.load(MODELS / f"{key}_cases.npz")
        self.feats = z["feats"].astype(np.float32); self.labels = z["labels"]
        self.thumbs, self.offsets = z["thumbs"], z["offsets"]

    @staticmethod
    @torch.no_grad()
    def embed(model, tf, img):
        f = model.forward_head(model.forward_features(tf(img).unsqueeze(0)), pre_logits=True)[0].numpy()
        return f / (np.linalg.norm(f) + 1e-8)

    def nearest(self, feat, k=3):
        sims = self.feats @ feat
        out = []
        for i in np.argsort(-sims)[:k]:
            b = self.thumbs[self.offsets[i]:self.offsets[i + 1]].tobytes()
            out.append((Image.open(io.BytesIO(b)), int(self.labels[i]), float(sims[i])))
        return out
