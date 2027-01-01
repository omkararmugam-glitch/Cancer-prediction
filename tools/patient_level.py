"""Several images of one patient -> one answer. Picks each module's combining rule on validation patients and scores it once on
test patients. Writes models/patients.json (used by trust.combine and shown in the app).

CT needs care: nearly every patient in the hospital collections has cancer, so "whole scan" scores would have almost no healthy
patients. A cancer patient's tumour-free slices are therefore also used as a stand-in for a healthy scan at the same hospital.

usage: python tools/patient_level.py [module ...]      (needs models/{key}_eval.npz from calibrate.py)
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from calibrate import boost, scale
from evalkit import MODELS, MODULES, SPLITS, meta, positives, split_rows
import trust

CT = ("lung", "kidney")
SCAN_FROM = 6          # from this many slices on, a CT set is read as a whole scan
NORMAL = {"lung": "Normal", "kidney": "Normal", "lung_histo": "Benign tissue", "colon_histo": "Benign tissue", "brain": "No tumor",
          "breast": "Normal", "oral": "Normal"}
# starting rule: pictures that all show the same spot are averaged; slices and tissue tiles may miss the tumour
DEFAULT = {"skin": {"k": 0}, "oral": {"k": 0}, "breast": {"k": 0}}
CHOICES = [{"k": 0}, {"k": 0, "geometric": True}, {"k": 1}, {"k": 2}, {"k": 3}]


def truth(y, pos, normal):
    """The commonest cancer class if any image shows cancer, else the commonest abnormal class, else normal."""
    c = y[np.isin(y, pos)]; c = c if len(c) else y[y != normal]
    return int(np.bincount(c if len(c) else y).argmax())


def patients(key, m, split):
    """[(probabilities, labels, source)] for every patient with at least two images."""
    z = np.load(MODELS / f"{key}_eval.npz"); cal = m["calibration"]; pos = positives(key, m)
    P = scale(boost(z[f"{split}_members"].mean(0), np.array(cal.get("class_bias") or [0] * len(m["classes"]))), cal["temperature"])
    y = z[f"{split}_y"]; paths = [p for p, _ in split_rows(key, split)]
    gid = {r["path"]: r["group"] for r in csv.DictReader(open(SPLITS / f"{key}_groups.csv"))}
    g = np.array([gid.get(p, p) for p in paths]); out = []
    for u in np.unique(g):
        i = np.flatnonzero(g == u); h = i[~np.isin(y[i], pos)]; src = paths[i[0]].split("/")[0]
        if len(i) >= 2:
            out.append((P[i], y[i], src))
        if key in CT and 3 <= len(h) < len(i):
            out.append((P[h], y[h], src))
    return out


def few(U, pos, sizes=(3, 4, 5), draws=3):
    """Small random sets, as a user would upload them; a cancer patient's set always holds at least one tumour slice."""
    rng = np.random.default_rng(0); out = []
    for P, y, src in U:
        c = np.isin(y, pos)
        for n in sizes:
            for _ in range(draws if len(P) > n else 0):
                i = rng.choice(len(P), n, replace=False)
                if c.any() and not c[i].any():
                    i[0] = rng.choice(np.flatnonzero(c))
                out.append((P[i], y[i], src))
    return out


def fit(U, pos):
    """Cancer yes/no from the three most suspicious slices and the average slice."""
    z = [np.sort(trust._logit(P[:, pos].sum(1)))[::-1] for P, _, _ in U]
    r = LogisticRegression(C=1, class_weight="balanced").fit([[v[:3].mean(), v.mean()] for v in z], [np.isin(y, pos).any() for _, y, _ in U])
    return {"coef": [round(float(v), 4) for v in r.coef_[0]], "intercept": round(float(r.intercept_[0]), 4)}


def score(U, rule, pos, normal, boot=1000):
    """Found and cleared are counted at the alert level of the app (rule["alert"]); *_at_half at a cancer probability of 50%."""
    Q = np.array([trust.combine(P, rule, pos) for P, _, _ in U]); t = np.array([truth(y, pos, normal) for _, y, _ in U])
    c = np.isin(t, pos); r = Q[:, pos].sum(1); hit = r >= rule.get("alert", 0.5); half = r >= 0.5; right = Q.argmax(1) == t; sure = Q.max(1) >= rule.get("abstain_below", 0)
    rng = np.random.default_rng(0)
    ci = lambda v: [round(float(q), 4) for q in np.quantile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(boot)], [0.025, 0.975])] if len(v) else None  # noqa: E731
    mean = lambda v: round(float(v.mean()), 4) if len(v) else None  # noqa: E731
    return {"cancer": int(c.sum()), "cancer_free": int((~c).sum()), "cancer_found": mean(hit[c]), "cancer_found_95ci": ci(hit[c]),
            "cancer_free_cleared": mean(~hit[~c]), "cancer_free_cleared_95ci": ci(~hit[~c]), "found_at_half": mean(half[c]), "cleared_at_half": mean(~half[~c]),
            "auc": round(float(roc_auc_score(c, r)), 4) if 0 < c.sum() < len(c) else None, "right_class": mean(right),
            "right_class_95ci": ci(right), "answered": mean(sure), "right_when_answering": mean(right[sure])}


def singles(U):
    return [(P[i:i + 1], y[i:i + 1], s) for P, y, s in U for i in range(len(P))]


def main(keys):
    f = MODELS / "patients.json"; out = json.loads(f.read_text()) if f.exists() else {}
    for key in keys:
        m = meta(key); pos = positives(key, m); normal = m["classes"].index(NORMAL[key]) if key in NORMAL else -1
        V, T = patients(key, m, "val"), patients(key, m, "test")
        if key in CT:
            big = [u for u in V if len(u[0]) >= SCAN_FROM]
            rule = {"k": 3, "per_class": True, "normal": normal, "scan_from": SCAN_FROM,
                    "risk": {"scan": fit(big, pos), "few": fit(few(V, pos), pos)}}
            V = big; sets = {"scan": [u for u in T if len(u[0]) >= SCAN_FROM], "few": few(T, pos)}
        else:  # best share of right classes on validation; the starting rule stays unless another one is over 1 point better
            right = lambda r: score(V, r, pos, normal, 1)["right_class"]  # noqa: E731
            rule = dict(DEFAULT.get(key, {"k": 2})); best = max(CHOICES, key=right)
            if right(best) > right(rule) + 0.01:
                rule = dict(best)
            sets = {"scan": T}
        Q = np.array([trust.combine(P, rule, pos) for P, _, _ in V]); t = np.array([truth(y, pos, normal) for _, y, _ in V])
        r, c = Q[:, pos].sum(1), np.isin(t, pos)  # alert level as for single images: the highest one, 0.5 at most, that flags 95% of validation cancers
        rule["alert"] = next((a for a in np.round(np.arange(0.5, 0.19, -0.05), 2).tolist() if (r[c] >= a).mean() >= 0.95), 0.2)
        ok = Q.argmax(1) == t; cut = [c for c in np.round(np.arange(0.4, 0.96, 0.01), 2) if (Q.max(1) >= c).mean() >= 0.7]
        half = [c for c in cut if 1 - ok[Q.max(1) >= c].mean() <= (1 - ok.mean()) / 2]
        rule["abstain_below"] = float(half[0] if half else cut[-1]) if ok.mean() < 1 else 0.0
        res = {n: {"one_image": score(singles(U), {"k": 1, "alert": m["threshold"]}, pos, normal), "together": score(U, rule, pos, normal),
                   "images_median": float(np.median([len(u[0]) for u in U]))} for n, U in sets.items()}
        if key in CT:
            for s in sorted({u[2] for u in sets["scan"]}):
                res.setdefault("by_source", {})[s] = score([u for u in sets["scan"] if u[2] == s], rule, pos, normal, 1)
        out[key] = {"rule": rule, "validation": score(V, rule, pos, normal), "test": res}
        print(key, json.dumps(rule))
        for n in sets:
            for w in ("one_image", "together"):
                r = res[n][w]; print(f"   {n:5s} {w:10s} alert: found {r['cancer_found']} (n {r['cancer']})  cleared {r['cancer_free_cleared']} (n {r['cancer_free']})  at 50%: {r['found_at_half']} {r['cleared_at_half']}  auc {r['auc']}  right class {r['right_class']}"
                                     f"  answers {r['answered']} right {r['right_when_answering']}")
        for s, r in res.get("by_source", {}).items():
            print(f"      {s:12s} found {r['cancer_found']} ({r['cancer']}) cleared {r['cancer_free_cleared']} ({r['cancer_free']})")
    f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODULES))
