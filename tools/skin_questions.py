"""Skin: photo + the patient's own answers (itch, growth, pain, change, bleeding, raised) + age and body site.

Data: PAD-UFES-20 (Brazil, phone photos). Two traps are avoided on purpose:
- "UNK" answers mark patients who were sent for a biopsy (90% of them malignant), so unknown always counts as "no".
- The answers are fitted on biopsy-confirmed training patients only: spots that were never biopsied are all benign, so fitting on
  everyone would partly teach the formula who gets a biopsy.
The weight of the photo against the answers comes from validation patients. The formula is then shifted so that, on validation,
it finds at least as many cancers as the photo alone: answers may remove false alarms, but not at the price of missed cancers. Writes "questions" into models/skin.json.

usage: python tools/skin_questions.py PAD_metadata.csv      (needs models/skin_eval.npz)
"""
import csv
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from calibrate import scale
from evalkit import MODELS, meta, split_rows
from trust import _logit, with_answers

ASK = {"itch": "itches", "grew": "has grown", "hurt": "hurts", "changed": "has changed", "bleed": "has bled", "elevation": "is raised above the skin"}


def main(path):
    info = {r["img_id"].rsplit(".", 1)[0]: r for r in csv.DictReader(open(path))}; m = meta("skin"); z = np.load(MODELS / "skin_eval.npz")
    sites = sorted({r["region"] for r in info.values() if r["region"]}); D = {}
    for s in ("train", "val", "test"):
        rows = split_rows("skin", s); k = [i for i, (p, _) in enumerate(rows) if p.startswith("pad_raw")]
        p = None if s == "train" else scale(z[f"{s}_members"].mean(0)[k], m["calibration"]["temperature"])
        D[s] = ([info[rows[i][0].split("/")[-1].rsplit(".", 1)[0]] for i in k], np.array([rows[i][1] for i in k]), p)
    age = float(np.mean([float(r["age"]) for r in D["train"][0] if r["age"]]))
    X = lambda s: np.array([[float(r[q].upper() == "TRUE") for q in ASK] + [float(r["age"] or age) / 50] + [float(r["region"] == g) for g in sites] for r in D[s][0]])  # noqa: E731
    biopsy = {s: np.array([r["biopsed"].upper() == "TRUE" for r in D[s][0]]) for s in D}; b = biopsy["train"]
    a = LogisticRegression(C=1, max_iter=5000).fit(X("train")[b], D["train"][1][b]); site = dict(zip(sites, a.coef_[0][len(ASK) + 1:]))
    mix = LogisticRegression(C=10).fit(np.c_[_logit(D["val"][2][:, 1]), a.decision_function(X("val"))], D["val"][1])
    t = D["val"][1] == 1; zv = mix.decision_function(np.c_[_logit(D["val"][2][:, 1]), a.decision_function(X("val"))])
    found = int((D["val"][2][t, 1] > 0.5).sum()); shift = max(0.0, -float(np.sort(zv[t])[::-1][found - 1]) + 1e-3)
    print(f"validation: photo finds {found} of {t.sum()} cancers, shift {shift:.2f}, cleared {(D['val'][2][~t, 1] <= .5).mean():.3f} -> {(zv[~t] + shift <= 0).mean():.3f}")
    spec = {"ask": ASK, "yes": {q: round(float(v), 4) for q, v in zip(ASK, a.coef_[0])}, "age": round(float(a.coef_[0][len(ASK)]), 4), "mean_age": round(age, 1),
            "site": {g: round(float(v), 4) for g, v in site.items()}, "mean_site": round(float(np.mean([site[r["region"]] for r in D["train"][0] if r["region"]])), 4),
            "intercept": round(float(a.intercept_[0]), 4),
            "mix": {"photo": round(float(mix.coef_[0][0]), 4), "answers": round(float(mix.coef_[0][1]), 4), "intercept": round(float(mix.intercept_[0]) + shift, 4)}}
    rows, y, P = D["test"]; yes = lambda r: {**{q: r[q].upper() == "TRUE" for q in ASK}, "age": float(r["age"] or 0) or None, "site": r["region"] or None}  # noqa: E731
    Q = np.array([with_answers(p, yes(r), spec) for p, r in zip(P, rows)]); out = {}
    for n, k in (("all", np.ones(len(y), bool)), ("biopsy_confirmed", biopsy["test"]), ("not_biopsied", ~biopsy["test"])):
        for w, q in (("photo", P), ("photo_and_answers", Q)):
            t, r = y[k] == 1, q[k][:, 1]; out.setdefault(n, {"patients_photos": int(k.sum())})[w] = {
                "accuracy": round(float(((r > 0.5) == t).mean()), 4), "auc": round(float(roc_auc_score(t, r)), 4) if 0 < t.sum() < len(t) else None,
                "cancer_found": round(float((r[t] > 0.5).mean()), 4) if t.any() else None, "cancer_free_cleared": round(float((r[~t] <= 0.5).mean()), 4)}
    spec["test"] = out; m["questions"] = spec; (MODELS / "skin.json").write_text(json.dumps(m, indent=1)); print(json.dumps({k: v for k, v in spec.items() if k != "test"})); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
