"""Calibrate a module's final model and choose when it should answer "not sure". Validation split only.

1. Temperature scaling (Guo et al. 2017): one number T, fitted on validation by minimising log-loss,
   divides the log-probabilities. It changes how confident the model says it is, never which class wins.
2. Cancer-alert threshold, re-picked on the calibrated validation probabilities: the highest value
   (from 0.5 down to 0.2) that still flags at least 95% of validation cancers.
3. Abstention ("not sure"): the app declines to give a class when the calibrated confidence is below a
   cut-off, or when the members of an ensemble disagree. The cut-off is the lowest one that halves the
   validation error rate while still answering at least 70% of images; if none does, the strictest one that
   still answers 70%.
4. The test split is scored once with these frozen choices: ECE and Brier score before and after,
   the alert's sensitivity and specificity, coverage and accuracy when answering, and the full
   risk-coverage curve for the Metrics tab.

usage: python tools/calibrate.py [--cached] [module ...]   (--cached reuses models/{key}_eval.npz instead of re-scoring)
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score

from evalkit import MODELS, MODULES, SPLITS, member_probs, members, meta, positives, split_rows

GRID = np.round(np.arange(0.40, 0.991, 0.01), 2)


def scale(p, T):
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def brier(p, y):
    oh = np.eye(p.shape[1])[y]
    return float(((p - oh) ** 2).sum(1).mean())


def reliability(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1); out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 3:
            out.append({"confidence": round(float(conf[m].mean()), 4), "accuracy": round(float((pred[m] == y[m]).mean()), 4), "n": int(m.sum())})
    return out


def group_bootstrap(paths, y, p, pos, key, n=2000):
    """95% intervals for accuracy and cancer AUC, resampling whole near-copy groups (patients/scans),
    because images inside a group are not independent."""
    gid = {r["path"]: r["group"] for r in csv.DictReader(open(SPLITS / f"{key}_groups.csv"))}
    g = np.array([gid.get(q, q) for q in paths]); ug = np.unique(g)
    idx = {u: np.flatnonzero(g == u) for u in ug}
    rng = np.random.default_rng(0); acc, auc = [], []
    yb, risk = np.isin(y, pos), p[:, pos].sum(1)
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        acc.append((p[ii].argmax(1) == y[ii]).mean())
        if 0 < yb[ii].sum() < len(ii):
            auc.append(roc_auc_score(yb[ii], risk[ii]))
    q = lambda v: [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]  # noqa: E731
    return {"accuracy_95ci": q(acc), "cancer_auc_95ci": q(auc) if auc else None, "test_groups": int(len(ug))}


def answers(p, disagree, tau):
    return (p.max(1) >= tau) & ~disagree


# Rare classes the model almost never predicts get a log-prior boost (logit adjustment, Menon et al. 2021),
# picked on validation: the boost with the best validation macro-F1; among ties the largest, so the rare class is favoured.
RARE = {"lung": "Benign"}


def boost(p, bias):
    z = np.log(np.clip(p, 1e-12, 1)) + bias
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def main(keys, cached=False):
    for key in keys:
        m = meta(key); m.pop("calibration", None)
        mems = None if cached else members(key, m); pos = positives(key, m); classes = m["classes"]
        data = {}
        for s in ("val", "test"):
            rows = split_rows(key, s)
            P = np.load(MODELS / f"{key}_eval.npz")[f"{s}_members"] if cached else member_probs(mems, [p for p, _ in rows])
            assert P.shape[1] == len(rows), f"{key}_eval.npz does not match splits/; run without --cached"
            data[s] = (P, np.array([y for _, y in rows]), [p for p, _ in rows])
        np.savez_compressed(MODELS / f"{key}_eval.npz", **{f"{s}_members": data[s][0] for s in data},
                            **{f"{s}_y": data[s][1] for s in data})
        (Pv, yv, _), (Pt, yt, _) = data["val"], data["test"]
        pv, pt = Pv.mean(0), Pt.mean(0)
        bias = np.zeros(len(classes))
        if key in RARE:
            ci = classes.index(RARE[key]); best = (-1, 0)
            for b in np.round(np.arange(0, 1.01, 0.05), 2):
                bb = bias.copy(); bb[ci] = b
                best = max(best, (round(f1_score(yv, boost(pv, bb).argmax(1), average="macro"), 4), b))
            bias[ci] = best[1]
            print(f"{key}: {RARE[key]} boost {best[1]} (val macro-F1 {best[0]})")
        pt_raw = pt
        pv, pt = boost(pv, bias), boost(pt, bias)
        dv = (Pv.argmax(2) != Pv[0].argmax(1)).any(0) if len(Pv) > 1 else np.zeros(len(yv), bool)
        dt = (Pt.argmax(2) != Pt[0].argmax(1)).any(0) if len(Pt) > 1 else np.zeros(len(yt), bool)

        T = float(minimize_scalar(lambda t: nll(scale(pv, t), yv), bounds=(0.05, 10), method="bounded").x)
        cv, ct = scale(pv, T), scale(pt, T)

        risk_v, canc_v = cv[:, pos].sum(1), np.isin(yv, pos)
        thr = 0.5
        for t in np.arange(0.5, 0.19, -0.05):
            thr = round(float(t), 2)
            if ((risk_v >= t) & canc_v).sum() >= 0.95 * canc_v.sum():
                break

        err_full = 1 - accuracy_score(yv, cv.argmax(1))
        tau = None
        for t in GRID:
            a = answers(cv, dv, t)
            if a.mean() < 0.70:
                break
            if a.any() and 1 - (cv[a].argmax(1) == yv[a]).mean() <= err_full / 2:
                tau = float(t); break
        if tau is None:  # cannot halve the error: the strictest cut-off that still answers 70% of validation
            tau = float(max([t for t in GRID if answers(cv, dv, t).mean() >= 0.70] or [0.5]))

        if m.get("abstain_below_fixed"):  # breast: cut-off that gave 90% right on validation and on two held-out hospitals
            tau = m["abstain_below_fixed"]

        yh = ct.argmax(1); risk_t, canc_t = ct[:, pos].sum(1), np.isin(yt, pos)
        a_t = answers(ct, dt, tau)
        curve = []
        for t in GRID:
            a = answers(ct, dt, t)
            curve.append({"cutoff": float(t), "coverage": round(float(a.mean()), 4),
                          "accuracy": round(float((ct[a].argmax(1) == yt[a]).mean()), 4) if a.any() else None})
        m.update({
            "threshold": thr, "test_ci": group_bootstrap(data["test"][2], yt, ct, pos, key),
            "test_accuracy": accuracy_score(yt, yh), "test_macro_f1": f1_score(yt, yh, average="macro"),
            "test_cancer_auc": roc_auc_score(canc_t, risk_t),
            "test_cancer_sensitivity": float(((risk_t >= thr) & canc_t).sum() / canc_t.sum()),
            "test_cancer_specificity": float(((risk_t < thr) & ~canc_t).sum() / (~canc_t).sum()),
            "confusion_matrix": confusion_matrix(yt, yh, labels=range(len(classes))).tolist(),
            "report": classification_report(yt, yh, labels=range(len(classes)), target_names=classes, output_dict=True, zero_division=0),
            "calibration": {
                "temperature": round(T, 4), "class_bias": [float(b) for b in bias], "abstain_below": tau, "abstain_if_members_disagree": len(Pv) > 1,
                "val_error_full": round(float(err_full), 4),
                "test_ece_before": round(ece(pt_raw, yt), 4), "test_ece_after": round(ece(ct, yt), 4),
                "test_brier_before": round(brier(pt_raw, yt), 4), "test_brier_after": round(brier(ct, yt), 4),
                "test_nll_before": round(nll(pt_raw, yt), 4), "test_nll_after": round(nll(ct, yt), 4),
                "test_coverage": round(float(a_t.mean()), 4),
                "test_accuracy_when_answering": round(float((yh[a_t] == yt[a_t]).mean()), 4) if a_t.any() else None,
                "reliability_after": reliability(ct, yt), "reliability_before": reliability(pt_raw, yt),
                "risk_coverage": curve,
            },
        })
        (MODELS / f"{key}.json").write_text(json.dumps(m, indent=1))
        c = m["calibration"]
        print(f"{key:12s} T={T:.2f} thr={thr} not-sure<{tau}  ECE {c['test_ece_before']:.3f}->{c['test_ece_after']:.3f}  "
              f"acc {m['test_accuracy']:.3f}  answers {c['test_coverage']:.0%} at {c['test_accuracy_when_answering']}  "
              f"sens {m['test_cancer_sensitivity']:.3f} spec {m['test_cancer_specificity']:.3f}", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--cached"]
    main(args or list(MODULES), "--cached" in sys.argv)
