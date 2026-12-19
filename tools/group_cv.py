"""5-fold group cross-validation for the small datasets (lung CT, breast ultrasound, oral photos).

Their single test split holds only 16 to 60 near-copy groups, so one test score swings by tens of points
depending on which patients land in it. Here every image is tested exactly once across 5 folds (groups never
cross folds), with an EfficientNet-B0 trained per fold exactly like train.py. The mean and spread across
folds is a far steadier estimate than one split. These fold models are only for scoring and are deleted.

usage: python tools/group_cv.py lung breast oral [--epochs 12]   -> models/group_cv.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import MODELS, MODULES, SPLITS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("modules", nargs="+"); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--weights", default=str(ROOT.parent / "effb0.pth")); a = ap.parse_args()
    out_path = MODELS / "group_cv.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    (SPLITS / "cv").mkdir(exist_ok=True)
    for key in a.modules:
        rows = [r for s in ("train", "val", "test") for r in csv.DictReader(open(SPLITS / f"{key}_{s}.csv"))]
        gid = {r["path"]: r["group"] for r in csv.DictReader(open(SPLITS / f"{key}_groups.csv"))}
        y = np.array([int(r["label"]) for r in rows]); g = np.array([gid[r["path"]] for r in rows])
        folds = [te for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, y, g)]
        pos = [list(MODULES[key]["dirs"]).index(c) for c in MODULES[key]["positive"]]
        res = []
        for f in range(5):
            te, va = folds[f], folds[(f + 1) % 5]
            tr = np.setdiff1d(np.arange(len(y)), np.concatenate([te, va]))
            for name, idx in (("train", tr), ("val", va), ("test", te)):
                with open(SPLITS / "cv" / f"{key}_f{f}_{name}.csv", "w", newline="") as fh:
                    w = csv.writer(fh); w.writerow(("path", "label")); w.writerows((rows[i]["path"], rows[i]["label"]) for i in idx)
            tag = f"_cvtmp{f}"
            subprocess.run([sys.executable, str(ROOT / "train.py"), key, "--epochs", str(a.epochs), "--weights", a.weights,
                            "--splits", f"cv/{key}_f{f}", "--tag", tag], check=True, env=os.environ, stdout=subprocess.DEVNULL)
            z = np.load(MODELS / f"{key}{tag}_probs.npz"); p, yt = z["test"], z["test_y"]
            yb = np.isin(yt, pos)
            res.append({"accuracy": accuracy_score(yt, p.argmax(1)), "macro_f1": f1_score(yt, p.argmax(1), average="macro"),
                        "cancer_auc": roc_auc_score(yb, p[:, pos].sum(1)) if 0 < yb.sum() < len(yb) else None, "n": int(len(yt))})
            for suffix in (".pt", ".json", "_probs.npz"):
                (MODELS / f"{key}{tag}{suffix}").unlink(missing_ok=True)
            print(key, f, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[-1].items()}, flush=True)
        summ = lambda k: [round(float(np.mean([r[k] for r in res if r[k] is not None])), 4),  # noqa: E731
                          round(float(np.std([r[k] for r in res if r[k] is not None])), 4)]
        out[key] = {"model": "EfficientNet-B0", "epochs": a.epochs, "folds": 5, "images": int(len(y)),
                    "accuracy_mean_sd": summ("accuracy"), "macro_f1_mean_sd": summ("macro_f1"),
                    "cancer_auc_mean_sd": summ("cancer_auc"), "per_fold": res}
        out_path.write_text(json.dumps(out, indent=1))
        print(key, out[key]["accuracy_mean_sd"], out[key]["cancer_auc_mean_sd"], flush=True)


if __name__ == "__main__":
    main()
