"""Score the final models on images from a different hospital or collection than they were trained on.

Free external sets we could reach (Kaggle and Hugging Face are blocked where the models are trained):
- Breast ultrasound -> BUS-BRA (Gomez-Flores et al. 2024, zenodo.org/records/8231412), scored before BUS-BRA
  was added to the breast training data (see README for this leave-one-hospital-out result).
- Brain MRI -> Br35H (1,500 tumour + 1,500 no-tumour slices; github.com/Chamoth/DS3). Scored as
  tumour vs no tumour: the brain model's Glioma + Meningioma + Pituitary probability.
- Lung CT: the "Chest CT-Scan images" set was used here first (model trained on IQ-OTH/NCCD only: cancer AUC
  0.812, sensitivity 96.7%, specificity 56.3% on 1,000 images). It is now part of the lung training data, so it
  is no longer an outside test; see README.
Images that are near-copies (NCC >= 0.95) of any image in our own dataset are removed first, so the
external score cannot leak. No threshold or model choice is made on these images.

usage: python tools/external_test.py EXT_DATA_DIR   -> models/external.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from evalkit import DATA, MODELS, member_probs, members, meta, positives, split_rows
sys.path.insert(0, str(Path(__file__).resolve().parent))
from near_dups import similarity, vector  # noqa: E402
from calibrate import scale  # noqa: E402

IMG = {".jpg", ".jpeg", ".png", ".bmp"}

SETS = {
    "brain": {"name": "Br35H (brain MRI, tumour vs no tumour)", "url": "https://github.com/Chamoth/DS3",
              "dirs": {1: ["br35h/Br35H Brain Tumor Detection 2020/yes"], 0: ["br35h/Br35H Brain Tumor Detection 2020/no"]}},
    "breast": {"name": "BUS-BRA (breast ultrasound, Brazil, 1,064 patients; benign vs malignant)",
               "url": "https://zenodo.org/records/8231412",
               "dirs": {1: ["/home/user/data/busbra_raw/malignant"], 0: ["/home/user/data/busbra_raw/benign"]}},
}


def main(root, keys=None):
    root = Path(root)
    out = json.loads((MODELS / "external.json").read_text()) if keys and (MODELS / "external.json").exists() else {}
    for key, spec in SETS.items():
        if keys and key not in keys:
            continue
        paths, ybin = [], []
        for lab, dirs in spec["dirs"].items():
            for d in dirs:
                if (root / d).exists():
                    files = sorted(p for p in (root / d).iterdir() if p.suffix.lower() in IMG)
                    paths += files; ybin += [lab] * len(files)
        if not paths:
            continue
        ybin = np.array(ybin, bool)
        ours = [p for s in ("train", "val", "test") for p, _ in split_rows(key, s)]
        V_ext = np.stack([vector(p) for p in paths]); V_our = np.stack([vector(DATA / p) for p in ours])
        dup = similarity(V_ext, V_our, rotations=False).max(1) >= 0.95
        keep = ~dup
        paths = [p for p, k in zip(paths, keep) if k]; ybin = ybin[keep]
        m = meta(key); pos = positives(key, m)
        P = member_probs(members(key, m), [str(p) for p in paths]).mean(0)
        T = m.get("calibration", {}).get("temperature", 1.0)
        risk = scale(P, T)[:, pos].sum(1); thr = m.get("threshold", 0.5)
        out[key] = {
            "dataset": spec["name"], "url": spec["url"], "images": int(len(paths)), "removed_as_near_copies_of_ours": int(dup.sum()),
            "cancer_images": int(ybin.sum()), "non_cancer_images": int((~ybin).sum()),
            "cancer_auc": round(float(roc_auc_score(ybin, risk)), 4),
            "sensitivity": round(float(((risk >= thr) & ybin).sum() / ybin.sum()), 4),
            "specificity": round(float(((risk < thr) & ~ybin).sum() / (~ybin).sum()), 4),
            "threshold": thr,
            "internal_cancer_auc": round(float(m["test_cancer_auc"]), 4),
        }
        print(key, out[key], flush=True)
    (MODELS / "external.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "ext_data", sys.argv[2:] or None)
