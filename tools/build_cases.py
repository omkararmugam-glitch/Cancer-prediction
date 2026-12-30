"""Similar-cases index: for each module, the model's own feature vectors and small thumbnails of up to
500 training images (stratified by class), so the app can show the training cases most like an upload.

Case-based retrieval is how radiologists reason ("this looks like these confirmed cases") and how recent
multimodal RAG systems ground their answers. It also exposes leakage: a near-perfect match means the
image (or a near-copy) was in the training data.

usage: python tools/build_cases.py [module ...]   -> models/{key}_cases.npz
"""
from __future__ import annotations

import io
import sys

import numpy as np
import torch

from evalkit import MODELS, MODULES, load_image, members, split_rows
from config import NO_REDISTRIBUTE  # noqa: E402  (evalkit puts the repo on the path)

PER_MODULE, THUMB = 500, 112


@torch.no_grad()
def embed(net, tf, images):
    out = []
    for i in range(0, len(images), 32):
        x = torch.stack([tf(im) for im in images[i:i + 32]])
        out.append(net.forward_head(net.forward_features(x), pre_logits=True))
    f = torch.cat(out).numpy()
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)


def main(keys):
    rng = np.random.default_rng(0)
    for key in keys:
        net, tf = members(key)[0]
        rows = [r for r in split_rows(key, "train") if not str(r[0]).startswith(NO_REDISTRIBUTE)]
        y = np.array([l for _, l in rows])
        share = PER_MODULE / len(rows)
        pick = np.concatenate([rng.choice(np.flatnonzero(y == c), min((y == c).sum(), max(1, round((y == c).sum() * share))), replace=False)
                               for c in np.unique(y)]) if len(rows) > PER_MODULE else np.arange(len(rows))
        imgs = [load_image(rows[i][0]) for i in pick]
        feats = embed(net, tf, imgs).astype(np.float16)
        blobs = []
        for im in imgs:
            t = im.copy(); t.thumbnail((THUMB, THUMB)); b = io.BytesIO(); t.save(b, "JPEG", quality=80); blobs.append(b.getvalue())
        offsets = np.cumsum([0] + [len(b) for b in blobs])
        np.savez_compressed(MODELS / f"{key}_cases.npz", feats=feats, labels=y[pick].astype(np.int16),
                            thumbs=np.frombuffer(b"".join(blobs), np.uint8), offsets=offsets.astype(np.int64))
        print(key, len(pick), f"{(MODELS / f'{key}_cases.npz').stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODULES))
