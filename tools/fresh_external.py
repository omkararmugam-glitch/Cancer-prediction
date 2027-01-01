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

usage: python tools/fresh_external.py EXT_DIR  -> models/external_fresh.json  (also --round2, --round3, --round12, --round13)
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

# Round 2 (Dec 2026): one more never-trained set per module, after the brain/skin/colon/oral sets above
# were added to training. Results go to models/external_fresh2.json.
SETS2 = {
    "brain": {"name": "Brain Tumor MRI Dataset (Nickparvar), its 1,311-image test folder", "url": "https://zenodo.org/records/12735702",
              "classes": {"Glioma": ["brain/Testing/glioma"],
                          "Meningioma": ["brain/Testing/meningioma"],
                          "No tumor": ["brain/Testing/notumor"],
                          "Pituitary": ["brain/Testing/pituitary"]}},
    "breast": {"name": "Sichuan Cancer Hospital breast ultrasound (China)", "url": "https://zenodo.org/records/25126723",
               "classes": {"Benign": ["breast_sorted/benign"], "Malignant": ["breast_sorted/malignant"]}},
    "colon_histo": {"name": "CRC-VAL-HE-7K colorectal tiles (Kather 2019, Germany)", "url": "https://zenodo.org/records/1214456",
                    "classes": {"Adenocarcinoma": ["crc7k/CRC-VAL-HE-7K/TUM"], "Benign tissue": ["crc7k/CRC-VAL-HE-7K/NORM"]}},
    "skin": {"name": "MED-NODE clinical photos (UMCG, Netherlands)", "url": "https://github.com/JungleHippo/melanoma-image-classification",
             "classes": {"Malignant": ["mn/complete_mednode_dataset/melanoma"], "Benign": ["mn/complete_mednode_dataset/naevus"]}},
}

# Round 8 (Dec 29 2026). BUSI-WHU stays unseen (models/external_fresh3.json). The oral photos joined training afterwards, so
# their score with the older model is kept in models/external_fresh3_before.json; don't score the current oral model on them.
SETS3 = {
    "breast": {"name": "BUSI-WHU breast ultrasound (Wuhan, China)", "url": "https://zenodo.org/records/23558392",
               "classes": {"Benign": ["whu_sorted/benign"], "Malignant": ["whu_sorted/malignant"]}},
    "oral": {"name": "Oral mucosal disease photos (Yu et al., China; 1,348 expert-labelled images)",
             "url": "https://huggingface.co/datasets/HRruiH/Dataset-of-oral-mucosal-diseases",
             "classes": {"Normal": ["oralmd_small/Normal"], "Oral cancer": ["oralmd_small/OCA"],
                         # leukoplakia, lichen planus and submucous fibrosis are WHO oral potentially malignant disorders
                         "Pre-cancer": ["oralmd_small/OLK", "oralmd_small/OLP", "oralmd_small/OSF"]}},
}

# Round 12 (Dec 31 2026). Both stay unseen: never train on them. The Iranian scans carry patient names, so they are only scored,
# never copied; there only the non-cancer scans have printed text, so read that score with care.
SETS4 = {
    "skin": {"name": "Hospital Italiano de Buenos Aires (Argentina), dermoscopy and clinical photos", "url": "https://www.kaggle.com/datasets/sani84/hiba-skin-lesion",
             "note": "Never trained on, but in round 13 it was used to reject one candidate model, so it is no longer a fully untouched test.",
             "classes": {"Malignant": ["hiba_sorted/malignant"], "Benign": ["hiba_sorted/benign"]}},
    "lung": {"name": "Chest CT slices from Iran (cancer vs non-cancer)", "url": "https://www.kaggle.com/datasets/orvile/ct-scan-images",
             "note": "Not an independent hospital: 51 scans copied from the Dutch training set were removed first, and more slices of the same patients may remain.",
             "classes": {"Malignant": ["iran_sorted/malignant"], "Normal": ["iran_sorted/normal"]}},
}

# Round 13 (Dec 31 2026), never trained on. pmram_clean = the 1,505 Bangladeshi scans without the 433 that copy a training scan
# (NCC >= 0.95, also after cropping). The colon set holds cancer only: two random tiles from each of 272 patients.
SETS5 = {
    "brain": {"name": "PMRAM brain MRI (hospitals in Bangladesh)", "url": "https://www.kaggle.com/datasets/orvile/pmram-bangladeshi-brain-cancer-mri-dataset",
              "classes": {"Glioma": ["pmram_clean/glioma"], "Meningioma": ["pmram_clean/meningioma"], "No tumor": ["pmram_clean/normal"], "Pituitary": ["pmram_clean/pituitary"]}},
    "colon_histo": {"name": "TCGA colon cancer tiles (US and other hospitals)", "url": "https://huggingface.co/datasets/dakomura/tcga-ut",
                    "classes": {"Adenocarcinoma": ["colon_sorted/adenocarcinoma"]}},
}

# The only lung CT set that is clean and never seen: one or two slices per person, so it can't test whole-patient answers.
SETS6 = {
    "lung": {"name": "Chest CT slices from Chennai, India (BIR lung dataset)", "url": "https://www.kaggle.com/datasets/prashanthidiary/bir-lung-dataset",
             "classes": {"Benign": ["birlung_raw/benign"], "Malignant": ["birlung_raw/malignant"], "Normal": ["birlung_raw/normal"]}},
}


def files(root, d):
    p = root / d
    return sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG) if p.exists() else []


def main(root, keys=None, sets=SETS, out_name="external_fresh.json"):
    root = Path(root); gate = trust.Gate()
    out_path = MODELS / out_name
    out = json.loads(out_path.read_text()) if keys and out_path.exists() else {}
    for key, spec in sets.items():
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
        if spec.get("note"):
            r["note"] = spec["note"]
        out[key] = r
        print(key, json.dumps(r), flush=True)
    out_path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--round2":  # python tools/fresh_external.py --round2 ROOT [module ...]
        main(args[1], args[2:] or None, SETS2, "external_fresh2.json")
    elif args and args[0] == "--round3":
        main(args[1], args[2:] or None, SETS3, "external_fresh3.json")
    elif args and args[0] == "--round12":
        main(args[1], args[2:] or None, SETS4, "external_fresh4.json")
    elif args and args[0] == "--round13":
        main(args[1], args[2:] or None, SETS5, "external_fresh5.json")
    elif args and args[0] == "--round14":
        main(args[1], args[2:] or None, SETS6, "external_fresh6.json")
    else:
        main(args[0] if args else "/home/user/ext_data/new", args[1:] or None)
