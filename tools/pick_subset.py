"""Choose the best average of freshly trained variants ({key}{tag}.pt) on VALIDATION macro F1, ship it, and score it once on test.

Use this instead of pick_upgrade.py when the split changed (a new hospital joined): the shipped model may have
trained on images that are now in validation or test, so it can't take part. Ties go to the smaller average.

usage: python tools/pick_subset.py oral _r8 _r8m _r8b2      then: python tools/calibrate.py oral
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ensemble import probs_for  # noqa: E402
from config import MODELS  # noqa: E402

key, tags = sys.argv[1], sys.argv[2:]
info = {t: json.loads((MODELS / f"{key}{t}.json").read_text()) for t in tags}
first = info[tags[0]]; n = len(first["classes"]); pos = [first["classes"].index(c) for c in first["positive"]]
mem = {t: {"file": f"{key}{t}.pt", "arch": a["arch"], "img": a["img"], "prep": a.get("prep")} for t, a in info.items()}
P = {t: {s: probs_for(key, mem[t], n, s) for s in ("val", "test")} for t in tags}
yv, yt = P[tags[0]]["val"][1], P[tags[0]]["test"][1]
avg = lambda c, s: np.mean([P[t][s][0] for t in c], 0)
scores = {c: round(float(f1_score(yv, avg(c, "val").argmax(1), average="macro")), 4)
          for r in range(1, len(tags) + 1) for c in itertools.combinations(tags, r)}
pick = max(scores, key=lambda c: (scores[c], -len(c)))
pt = avg(pick, "test"); risk = pt[:, pos].sum(1); can = np.isin(yt, pos)
print(key, "val macro-F1", {" + ".join(c): v for c, v in scores.items()}, "->", pick)
print("test acc", round(accuracy_score(yt, pt.argmax(1)), 4), "AUC", round(roc_auc_score(can, risk), 4))
old = json.loads((MODELS / f"{key}.json").read_text()); new = dict(first)
for k in ("threshold", "about"):
    if k in old: new[k] = old[k]
new.update({"members": [mem[t] for t in pick], "arch": " + ".join(mem[t]["arch"] for t in pick),
            "selected": "average of " + ", ".join(pick) + ", chosen on validation macro F1", "val_macro_f1_candidates": {" + ".join(c): v for c, v in scores.items()},
            "test_accuracy": accuracy_score(yt, pt.argmax(1)), "test_macro_f1": f1_score(yt, pt.argmax(1), average="macro"),
            "test_cancer_auc": roc_auc_score(can, risk), "confusion_matrix": confusion_matrix(yt, pt.argmax(1)).tolist()})
(MODELS / f"{key}.json").write_text(json.dumps(new, indent=1))
