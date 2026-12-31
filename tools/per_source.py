"""Test scores per data source (hospital) for modules trained on more than one source.

usage: python tools/per_source.py lung breast   -> adds "test_by_source" to models/{key}.json
(run after tools/calibrate.py, which saves the test probabilities in models/{key}_eval.npz)
"""
import json
import sys

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from calibrate import boost, scale
from evalkit import MODELS, meta, positives, split_rows

NAMES = {"lung_raw": "IQ-OTH/NCCD (Iraq)", "chestct_raw": "Chest CT-Scan images", "breast_raw": "BUSI (Egypt)",
         "busbra_raw": "BUS-BRA (Brazil)", "busuclm_raw": "BUS-UCLM (Spain)", "bcmid_raw": "BCMID (Alexandria, Egypt)", "sd198_raw": "SD-198 clinical photos", "derm7pt_raw": "Derm7pt dermoscopy (Italy)", "brain_raw": "Original brain MRI set (mostly T1 contrast)",
         "bvh_raw": "Bahawal Victoria Hospital, Pakistan (T2)", "skin_raw": "ISIC dermoscopy",
         "fitz_raw": "Fitzpatrick17k clinical photos", "lc25000_raw": "LC25000 (USA)",
         "bari_raw": "IRCCS Istituto Tumori Bari (Italy)", "oral_raw": "Original oral photo set",
         "oralz_raw": "Oral lips/tongue photos (Zenodo)",
         "uscases_raw": "ultrasoundcases.info (Netherlands, via BUS-CoT)", "buscotweb_raw": "Published case reports (via BUS-CoT)",
         "tuhd_raw": "Thammasat University Hospital (Thailand, via BUS-CoT)", "us3m_raw": "US3M (Harbin, China)", "buet_raw": "BUET (Dhaka, Bangladesh)",
         "kidney_raw": "CT KIDNEY (Dhaka, Bangladesh)", "kits_raw": "KiTS (USA)", "bcn_raw": "BCN20000 (Barcelona, Spain)", "milk_raw": "MILK10k (several hospitals)", "lunghist_raw": "LungHist700 (Spain)", "wsss_raw": "WSSS4LUAD (Guangdong, China)",
         "dx_raw": "Lung-PET-CT-Dx (China)", "nsclc_raw": "NSCLC-Radiomics (Maastricht, Netherlands)", "lndb_raw": "LNDb (Porto, Portugal)", "msd_raw": "MSD lung (USA)",
         "kits23_raw": "KiTS23, 279 newer patients (USA)", "pad_raw": "PAD-UFES-20 phone photos (Brazil)", "tcga_raw": "TCGA-UT (hospitals kept out of training)",
         "whu_raw": "BUSI-WHU (Wuhan, China)", "photomoci_raw": "PhotoMOCI (Palermo, Italy)", "oraltrid_raw": "OralTriD lesion photos", "oralmd_raw": "Oral mucosal disease photos (China, Hugging Face)"}

for key in sys.argv[1:]:
    m = meta(key); pos = positives(key, m)
    z = np.load(MODELS / f"{key}_eval.npz")
    cal = m["calibration"]; p = z["test_members"].mean(0)
    p = scale(boost(p, np.array(cal.get("class_bias") or [0.0] * p.shape[1])), cal["temperature"]); y = z["test_y"]
    src = np.array([path.split("/")[0] for path, _ in split_rows(key, "test")])
    out = {}
    for s in np.unique(src):
        k = src == s; yb = np.isin(y[k], pos); risk = p[k][:, pos].sum(1)
        out[NAMES.get(s, s)] = {"images": int(k.sum()), "accuracy": round(float(accuracy_score(y[k], p[k].argmax(1))), 4),
                                "cancer_auc": round(float(roc_auc_score(yb, risk)), 4) if 0 < yb.sum() < len(yb) else None,
                                "sensitivity": round(float(((risk >= m["threshold"]) & yb).sum() / max(1, yb.sum())), 4),
                                "specificity": round(float(((risk < m["threshold"]) & ~yb).sum() / max(1, (~yb).sum())), 4)}
    m["test_by_source"] = out
    (MODELS / f"{key}.json").write_text(json.dumps(m, indent=1))
    print(key, json.dumps(out, indent=1))
