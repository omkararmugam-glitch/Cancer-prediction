"""Shipped model vs an upgraded retrain ({key}{tag}.pt) vs all of them averaged, chosen on VALIDATION macro F1 only
(ties keep the shipped model). Writes the winner's members into models/{key}.json and scores it once on test.

usage: python tools/pick_upgrade.py skin _v2
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ensemble import probs_for  # noqa: E402
from config import MODELS  # noqa: E402

key, tag = sys.argv[1], sys.argv[2]
base = json.loads((MODELS / f"{key}.json").read_text()); alt = json.loads((MODELS / f"{key}{tag}.json").read_text())
n = len(base["classes"]); pos = [base["classes"].index(c) for c in base["positive"]]
ship = base.get("members") or [{"file": f"{key}.pt", "arch": base["arch"], "img": base.get("img") or 224, "prep": base.get("prep")}]
new = [{"file": f"{key}{tag}.pt", "arch": alt["arch"], "img": alt["img"], "prep": alt.get("prep")}]
P = {}
for mem in ship + new:
    P[mem["file"]] = {s: probs_for(key, mem, n, s) for s in ("val", "test")}
yv, yt = P[new[0]["file"]]["val"][1], P[new[0]["file"]]["test"][1]
avg = lambda mems, s: np.mean([P[m["file"]][s][0] for m in mems], 0)
cands = {"shipped": ship, "upgrade": new, "all averaged": ship + new}
scores = {k: round(f1_score(yv, avg(v, "val").argmax(1), average="macro"), 4) for k, v in cands.items()}
order = {"shipped": 0, "upgrade": 1, "all averaged": 2}
pick = max(scores, key=lambda k: (scores[k], -order[k]))
pt = avg(cands[pick], "test"); risk = pt[:, pos].sum(1); can = np.isin(yt, pos)
print(key, "val macro-F1", scores, "->", pick, "| test acc", round(accuracy_score(yt, pt.argmax(1)), 4), "AUC", round(roc_auc_score(can, risk), 4))
if pick != "shipped":
    base.update({"members": cands[pick], "selected": f"{pick} ({tag})", "arch": " + ".join(m["arch"] for m in cands[pick]),
                 "test_accuracy": accuracy_score(yt, pt.argmax(1)), "test_macro_f1": f1_score(yt, pt.argmax(1), average="macro"),
                 "test_cancer_auc": roc_auc_score(can, risk), "confusion_matrix": confusion_matrix(yt, pt.argmax(1)).tolist(),
                 "val_macro_f1_upgrade_check": scores})
    (MODELS / f"{key}.json").write_text(json.dumps(base, indent=1))
