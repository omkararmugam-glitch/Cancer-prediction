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


def _logit(p):
    return np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))


def combine(P: np.ndarray, rule: dict, pos):
    """One answer from several images of the same patient (or of the same lesion).

    P: (n_images, n_classes) calibrated probabilities; rule: the module's entry in models/patients.json, chosen on validation
    patients by tools/patient_level.py; pos: indices of the cancer classes.
    A tumour shows on a few slices only, so a plain average would hide it. "k" averages the k most suspicious images (0 = all,
    used for photos that all show the same spot). CT modules also carry a small fitted formula ("risk") that turns the three most
    suspicious slices and the average slice into the patient's cancer probability; whole scans and small sets have their own."""
    P = np.asarray(P, dtype=float); r = P[:, pos].sum(1); k = rule.get("k") or len(P)
    if rule.get("per_class"):  # CT: a cyst or stone also shows on some slices only; "normal" must hold on the least normal ones
        q = np.sort(P, 0)[::-1][:k].mean(0); nor = rule["normal"]; q[nor] = np.sort(P[:, nor])[:k].mean()
    elif rule.get("geometric"):
        q = np.exp(np.log(np.clip(P[np.argsort(-r)[:k]], 1e-4, 1)).mean(0))
    else:
        q = P[np.argsort(-r)[:k]].mean(0)
    q = q / q.sum()
    if rule.get("risk"):
        f = rule["risk"]["scan" if len(P) >= rule["scan_from"] else "few"]; z = np.sort(_logit(r))[::-1]
        risk = 1 / (1 + np.exp(-(f["coef"][0] * z[:3].mean() + f["coef"][1] * z.mean() + f["intercept"])))
        c = np.zeros(len(q), bool); c[pos] = True
        q = np.where(c, q / max(q[c].sum(), 1e-9) * risk, q / max(q[~c].sum(), 1e-9) * (1 - risk))
    return q


def decide_patient(P, rule, pos):
    """Combined probabilities, whether the app should say "not sure", and the reason."""
    q = combine(P, rule, pos); cut = rule.get("abstain_below", 0.0)
    return q, bool(q.max() < cut), f"confidence {q.max():.0%} is below the {cut:.0%} cut-off for several images" if q.max() < cut else ""


def with_answers(p, answers: dict, spec: dict):
    """Skin only: photo probability plus the patient's own answers (models/skin.json "questions", tools/skin_questions.py).

    answers: {question: True/False, "age": number or None, "site": name or None}. Anything not answered counts as "no" or as the
    average patient, never as a signal of its own."""
    z = spec["intercept"] + sum(w for q, w in spec["yes"].items() if answers.get(q))
    z += spec["age"] * ((answers.get("age") or spec["mean_age"]) / 50) + spec["site"].get(answers.get("site") or "", spec["mean_site"])
    m = spec["mix"]; malignant = 1 / (1 + np.exp(-(m["photo"] * _logit(p[1]) + m["answers"] * z + m["intercept"])))
    return np.array([1 - malignant, malignant])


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
        k = int(pr.argmax()); cut = float(self.cut)
        # Mouth and skin photos vary far more than scans, so the shared cut-off turned 6-7% of real ones away. When the kind of image is
        # beyond doubt, the module's own cut-off counts; such an image is analysed with a caution ("unusual").
        unusual = bool(cut < d <= float(self.own_cuts[k]) and pr[k] >= 0.99)
        return {"module": self.keys[k], "module_prob": float(pr[k]), "distance": float(d), "cutoff": cut,
                "unfamiliar": bool(d > cut and not unusual), "unusual": unusual}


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
