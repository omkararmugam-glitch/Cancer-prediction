"""Choose between the standard model ({key}.pt), the strong-augmentation model ({key}_s.pt) and their average,
on the VALIDATION split only (macro F1, ties -> simpler). Writes the chosen members into models/{key}.json.

usage: python tools/pick_variant.py breast skin
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ensemble import probs_for  # noqa: E402
from config import MODELS  # noqa: E402

for key in sys.argv[1:]:
    base = json.loads((MODELS / f"{key}.json").read_text()); strong = json.loads((MODELS / f"{key}_s.json").read_text())
    n = len(base["classes"])
    a = {"file": f"{key}.pt", "arch": base["arch"], "img": base["img"], "prep": base.get("prep")}
    b = {"file": f"{key}_s.pt", "arch": strong["arch"], "img": strong["img"], "prep": strong.get("prep")}
    pa, yv = probs_for(key, a, n, "val"); pb, _ = probs_for(key, b, n, "val")
    cands = {"standard": ([a], pa), "strong": ([b], pb), "average": ([a, b], (pa + pb) / 2)}
    order = {"standard": 0, "strong": 1, "average": 2}
    scores = {k: round(f1_score(yv, p.argmax(1), average="macro"), 4) for k, (_, p) in cands.items()}
    pick = max(scores, key=lambda k: (scores[k], -order[k]))
    print(key, "val macro-F1", scores, "->", pick)
    base["members"] = cands[pick][0]; base["selected"] = pick; base["val_macro_f1_by_variant"] = scores
    if pick != "standard":  # score the chosen combination once on test
        pt = np.mean([probs_for(key, m, n, "test")[0] for m in cands[pick][0]], 0); yt = probs_for(key, a, n, "test")[1]
        pos = [base["classes"].index(c) for c in base["positive"]]; risk = pt[:, pos].sum(1); can = np.isin(yt, pos)
        base.update({"test_accuracy": accuracy_score(yt, pt.argmax(1)), "test_macro_f1": f1_score(yt, pt.argmax(1), average="macro"),
                     "test_cancer_auc": roc_auc_score(can, risk), "confusion_matrix": confusion_matrix(yt, pt.argmax(1)).tolist()})
        base["arch"] = " + ".join(m["arch"] for m in base["members"])
    (MODELS / f"{key}.json").write_text(json.dumps(base, indent=1))
