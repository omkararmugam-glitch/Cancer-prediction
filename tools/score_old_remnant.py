"""Score the random-split models on their full old test set and on its 'clean remnant' (old test images
with no near-copy or shared group in the old training set). Run once, before retraining.
usage: python tools/score_old_remnant.py OLD_MODELS_DIR"""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from common import build_model, make_eval_tf
from config import DATA, MODELS, MODULES, SPLITS
torch.set_num_threads(4)
old = Path(sys.argv[1]); audit = json.loads((MODELS / "leakage.json").read_text())

@torch.no_grad()
def probs(meta, paths, n):
    members = meta.get("members") or [{"file": f"{meta['_key']}.pt", "arch": meta.get("arch", "efficientnet_b0"), "img": meta.get("img") or 224}]
    out = 0
    for s in members:
        m = build_model(n, arch=s["arch"]); m.load_state_dict(torch.load(old / s["file"], map_location="cpu")); m.eval()
        tf = make_eval_tf(s.get("img") or 224, s.get("prep"))
        out = out + torch.cat([m(torch.stack([tf(Image.open(DATA / p).convert("RGB")) for p in paths[i:i+32]])).softmax(1) for i in range(0, len(paths), 32)]).numpy()
    return out / len(members)

for key, mod in MODULES.items():
    meta = json.loads((old / f"{key}.json").read_text()); meta["_key"] = key
    rows = list(csv.DictReader(open(SPLITS / "random" / f"{key}_test.csv")))
    paths = [r["path"] for r in rows]; y = np.array([int(r["label"]) for r in rows])
    P = probs(meta, paths, len(mod["dirs"]))
    clean = set(audit[key]["old_test_clean"]); mk = np.array([p in clean for p in paths])
    pos = [list(mod["dirs"]).index(c) for c in mod["positive"]]
    def sc(m):
        yb = np.isin(y[m], pos)
        return {"n": int(m.sum()), "accuracy": round(accuracy_score(y[m], P[m].argmax(1)), 4),
                "macro_f1": round(f1_score(y[m], P[m].argmax(1), average="macro"), 4),
                "cancer_auc": round(roc_auc_score(yb, P[m][:, pos].sum(1)), 4) if 0 < yb.sum() < len(yb) else None}
    audit[key]["old_model_on_old_test"] = sc(np.ones(len(y), bool))
    audit[key]["old_model_on_clean_remnant"] = sc(mk)
    print(key, audit[key]["old_model_on_old_test"], audit[key]["old_model_on_clean_remnant"], flush=True)
(MODELS / "leakage.json").write_text(json.dumps(audit, indent=1))
