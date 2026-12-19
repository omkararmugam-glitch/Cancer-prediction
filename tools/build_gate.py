"""Wrong-image gate: is the upload the kind of image this module was trained on?

A frozen ImageNet EfficientNet-B0 turns every image into a 1,280-number feature vector. On those features:
- a logistic regression tells the 8 modalities apart (brain MRI, dermoscopy, breast ultrasound, lung CT,
  kidney CT, lung tissue, colon tissue, mouth photo), so the app can say "this looks like a kidney CT";
- a Mahalanobis distance to the nearest modality (class means + one shared, shrunk covariance; Lee et al.
  2018) flags images unlike any training data (a selfie, a document, a cat). The cut-off accepts 99% of
  validation images from the 8 datasets.
Training images only fit the gate; validation images set the cut-off; test images and a handful of
everyday photos from scikit-image are used once to report how well it works.

usage: python tools/build_gate.py      -> models/gate.npz, models/imagenet_b0.pt, models/gate.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import timm
import torch
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression

from evalkit import MODELS, MODULES, ROOT, load_image, split_rows

sys.path.insert(0, str(ROOT))
from common import make_eval_tf  # noqa: E402

PER_MODULE = {"train": 500, "val": 150, "test": 150}
BACKBONE = MODELS / "imagenet_b0.pt"


def backbone():
    net = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
    sd = torch.load(BACKBONE, map_location="cpu")
    net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    return net.eval()


@torch.no_grad()
def embed(net, images, bs=32):
    tf = make_eval_tf(224); out = []
    for i in range(0, len(images), bs):
        out.append(net(torch.stack([tf(im) for im in images[i:i + bs]])))
    return torch.cat(out).numpy().astype(np.float64)


def main():
    if not BACKBONE.exists():  # ship the ImageNet weights in half precision (10 MB) so the app needs no download
        sd = torch.load(ROOT.parent / "effb0.pth", map_location="cpu")
        torch.save({k: v.half() for k, v in sd.items() if not k.startswith("classifier.")}, BACKBONE)
    net = backbone(); rng = np.random.default_rng(0)
    keys = list(MODULES); F, Y = {}, {}
    for s, n in PER_MODULE.items():
        feats, labels = [], []
        for k_i, key in enumerate(keys):
            rows = split_rows(key, s)
            pick = rng.choice(len(rows), min(n, len(rows)), replace=False)
            feats.append(embed(net, [load_image(rows[i][0]) for i in pick])); labels += [k_i] * len(pick)
            print(s, key, len(pick), flush=True)
        F[s], Y[s] = np.concatenate(feats), np.array(labels)

    mu, sd = F["train"].mean(0), F["train"].std(0) + 1e-6
    Z = {s: (F[s] - mu) / sd for s in F}
    clf = LogisticRegression(max_iter=3000, C=0.5).fit(Z["train"], Y["train"])
    means = np.stack([Z["train"][Y["train"] == k].mean(0) for k in range(len(keys))])
    resid = Z["train"] - means[Y["train"]]
    prec = LedoitWolf().fit(resid).precision_

    def dist(Zx):
        d = np.stack([np.einsum("ij,jk,ik->i", Zx - mu_k, prec, Zx - mu_k) for mu_k in means], 1)
        return np.sqrt(d.min(1))

    cut = float(np.quantile(dist(Z["val"]), 0.99))
    acc = {s: float((clf.predict(Z[s]) == Y[s]).mean()) for s in ("val", "test")}
    test_ok = float((dist(Z["test"]) <= cut).mean())

    # everyday photos the gate has never seen: they should be refused
    from skimage import data as skd
    names = ["astronaut", "coffee", "chelsea", "rocket", "camera", "coins", "horse", "page", "text",
             "moon", "hubble_deep_field", "immunohistochemistry", "retina", "skin", "motorcycle_left", "cat"]
    from PIL import Image
    imgs, used = [], []
    for n in names:
        try:
            a = getattr(skd, n)()
            if a.dtype == bool:
                a = a.astype(np.uint8) * 255
            imgs.append(Image.fromarray(np.asarray(a)).convert("RGB")); used.append(n)
        except Exception:
            pass
    d_ood = dist((embed(net, imgs) - mu) / sd) if imgs else np.array([])
    refused = {n: bool(d > cut) for n, d in zip(used, d_ood)}

    np.savez_compressed(MODELS / "gate.npz", mu=mu.astype(np.float32), sd=sd.astype(np.float32),
                        coef=clf.coef_.astype(np.float32), intercept=clf.intercept_.astype(np.float32),
                        means=means.astype(np.float32), prec=prec.astype(np.float32), cut=np.float32(cut),
                        keys=np.array(keys))
    report = {"modality_accuracy_val": round(acc["val"], 4), "modality_accuracy_test": round(acc["test"], 4),
              "distance_cutoff": round(cut, 3), "test_images_accepted": round(test_ok, 4),
              "everyday_photos_refused": round(float(np.mean(list(refused.values()))), 4) if refused else None,
              "everyday_photos": refused, "per_module_images": PER_MODULE}
    (MODELS / "gate.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
