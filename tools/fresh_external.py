"""Second round of outside tests (Dec 20 2026): free image sets from hospitals and collections the models never saw.

Sets (all from zenodo.org, CC BY 4.0):
- brain  : Bahawal Victoria Hospital, Pakistan (zenodo 7047164): glioma, meningioma, pituitary adenoma MRI slices.
- colon  : Kather et al. 2016 colorectal texture tiles, Mannheim, Germany (zenodo 53169): TUMOR vs normal MUCOSA.
- oral   : "Oral Cancer Image Classification" photos (zenodo 11371663): cancer vs healthy.
- skin   : Fitzpatrick17k "Fitz Selected" clinical photos (zenodo 17470940): melanoma, BCC, SCC vs nevus, BKL, DF.
           These are phone/clinic photos, not dermoscopy, so this is a test across image types too.
No free outside set could be reached for kidney CT, lung CT or lung tissue (Kaggle, Hugging Face, figshare and
Mendeley files are blocked from where the models are trained).

Images that are near-copies (NCC >= 0.95) of any image in our own data are removed first. The models, thresholds
and "not sure" rules are the shipped ones; nothing is tuned on these images.

usage: python tools/fresh_external.py EXT_DIR  -> models/external_fresh.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from evalkit import DATA, MODELS, member_probs, members, meta, positives, split_rows
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from near_dups import similarity, vector  # noqa: E402
import trust  # noqa: E402

IMG = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SETS = {
    "brain": {"name": "Bahawal Victoria Hospital brain MRI (Pakistan)", "url": "https://zenodo.org/records/7047164",
              "classes": {"Glioma": ["bvh/Gliomas"], "Meningioma": ["bvh/Meningioma"], "Pituitary": ["bvh/adnoma"]}},
    "colon_histo": {"name": "Kather 2016 colorectal histology tiles (Germany)", "url": "https://zenodo.org/records/53169",
                    "classes": {"Adenocarcinoma": ["kather/Kather_texture_2016_image_tiles_5000/01_TUMOR"],
                                "Benign tissue": ["kather/Kather_texture_2016_image_tiles_5000/06_MUCOSA"]}},
    "oral": {"name": "Oral Cancer Image Classification photos", "url": "https://zenodo.org/records/11371663",
             "classes": {"Oral cancer": ["oralz/train/cancer", "oralz/valid/cancer", "oralz/test/cancer"],
                         "Normal": ["oralz/train/healthy", "oralz/valid/healthy", "oralz/test/healthy"]}},
    "skin": {"name": "Fitzpatrick17k clinical photos, 'Fitz Selected' subset", "url": "https://zenodo.org/records/17470940",
             "classes": {"Malignant": ["fitz/mel", "fitz/bcc", "fitz/scc"],
                         "Benign": ["fitz/nv", "fitz/bkl", "fitz/df"]}},
}


def files(root, d):
    p = root / d
    return sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG) if p.exists() else []


def main(root, keys=None):
    root = Path(root); gate = trust.Gate()
    out_path = MODELS / "external_fresh.json"
    out = json.loads(out_path.read_text()) if keys and out_path.exists() else {}
    for key, spec in SETS.items():
        if keys and key not in keys:
            continue
        m = meta(key); classes = m["classes"]; pos = positives(key, m)
        paths, y = [], []
        for cname, dirs in spec["classes"].items():
            for d in dirs:
                fs = files(root, d); paths += fs; y += [classes.index(cname)] * len(fs)
        if not paths:
            print(key, "no images found"); continue
        y = np.array(y)
        ours = [p for s in ("train", "val", "test") for p, _ in split_rows(key, s)]
        V_ext = np.stack([vector(p) for p in paths]); V_our = np.stack([vector(DATA / p) for p in ours])
        dup = similarity(V_ext, V_our, rotations=key.endswith("histo")).max(1) >= 0.95
        paths = [p for p, k in zip(paths, ~dup) if k]; y = y[~dup]
        P = member_probs(members(key, m), [str(p) for p in paths])  # (members, n, classes)
        dec = [trust.decide(P[:, i], m) for i in range(len(paths))]
        prob = np.stack([d[0] for d in dec]); unsure = np.array([d[1] for d in dec])
        pred = prob.argmax(1); risk = prob[:, pos].sum(1); thr = m.get("threshold", 0.5)
        cancer = np.isin(y, pos)
        from PIL import Image
        import torch
        with torch.no_grad():
            gs = [gate.check(Image.open(p).convert("RGB")) for p in paths]
        gate_ok = np.array([not (g["unfamiliar"] or (g["module"] != key and g["module_prob"] >= 0.8)) for g in gs])  # same rule as the app
        r = {"dataset": spec["name"], "url": spec["url"], "images": int(len(paths)),
             "removed_as_near_copies_of_ours": int(dup.sum()),
             "accuracy": round(float((pred == y).mean()), 4),
             "per_class": {c: {"images": int((y == i).sum()), "correct": round(float((pred[y == i] == i).mean()), 4)}
                           for i, c in enumerate(classes) if (y == i).any()},
             "answered": round(float((~unsure).mean()), 4),
             "accuracy_when_answered": round(float((pred[~unsure] == y[~unsure]).mean()), 4) if (~unsure).any() else None,
             "gate_accepts": round(float(gate_ok.mean()), 4),
             "internal_test_accuracy": round(float(m["test_accuracy"]), 4)}
        if cancer.any() and (~cancer).any():
            r.update({"cancer_auc": round(float(roc_auc_score(cancer, risk)), 4),
                      "sensitivity": round(float(((risk >= thr) & cancer).sum() / cancer.sum()), 4),
                      "specificity": round(float(((risk < thr) & ~cancer).sum() / (~cancer).sum()), 4),
                      "internal_cancer_auc": round(float(m["test_cancer_auc"]), 4)})
        else:
            r["tumour_detected"] = round(float((risk >= thr)[cancer].mean()), 4)
        out[key] = r
        print(key, json.dumps(r), flush=True)
    out_path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/user/ext_data/new", sys.argv[2:] or None)
