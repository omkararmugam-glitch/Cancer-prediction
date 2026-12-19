"""Score the final models on images from a different hospital or collection than they were trained on.

Free external sets we could reach (Kaggle and Hugging Face are blocked where the models are trained):
- Brain MRI -> Br35H (1,500 tumour + 1,500 no-tumour slices; github.com/Chamoth/DS3). Scored as
  tumour vs no tumour: the brain model's Glioma + Meningioma + Pituitary probability.
- Lung CT -> "Chest CT-Scan images" (adenocarcinoma, large-cell and squamous carcinoma, normal; 1,000 images;
  github.com/hallowshaw/Lung-Cancer-Prediction-using-CNN-and-Transfer-Learning). Scored as cancer vs normal.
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
    "lung": {"name": "Chest CT-Scan images (cancer vs normal)",
             "url": "https://github.com/hallowshaw/Lung-Cancer-Prediction-using-CNN-and-Transfer-Learning",
             "dirs": {1: [f"chestct/dataset/{s}/{c}" for s in ("train", "valid", "test")
                          for c in ("adenocarcinoma", "large.cell.carcinoma", "squamous.cell.carcinoma",
                                    "adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib", "large.cell.carcinoma_left.hilum_T2_N2_M0_IIIa",
                                    "squamous.cell.carcinoma_left.hilum_T1_N2_M0_IIIa")],
                      0: [f"chestct/dataset/{s}/normal" for s in ("train", "valid", "test")]}},
}


def main(root):
    root = Path(root); out = {}
    for key, spec in SETS.items():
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
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "ext_data")
