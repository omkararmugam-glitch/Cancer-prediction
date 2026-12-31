"""Run every image in test_images/ through the same pipeline the app uses and score it.

usage: python tests/evaluate_test_images.py [--no-tta] [--csv results.csv]
"""
import argparse, ast, csv, io, json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from common import build_model, make_eval_tf  # noqa: E402
from config import MODELS, MODULES  # noqa: E402
import trust  # noqa: E402

FOLDER_TO_MODULE = {"brain_mri": "brain", "skin_lesion": "skin", "breast_ultrasound": "breast", "lung_ct": "lung",
                    "kidney_ct": "kidney", "lung_histopathology": "lung_histo",
                    "colon_histopathology": "colon_histo", "oral_photo": "oral"}

# reuse the app's exact upload + prediction code (without starting Streamlit)
_src = (ROOT / "app.py").read_text()
_fns = [n for n in ast.parse(_src).body if (isinstance(n, ast.FunctionDef) and n.name in
        ("to_rgb", "read_dicom", "read_upload", "predict")) or
        (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MAX_SIDE")]
APP = {"io": io, "np": np, "Image": Image, "ImageOps": ImageOps, "torch": torch}
exec(compile(ast.Module(_fns, []), "app.py", "exec"), APP)


class Upload:
    def __init__(self, path):
        self.name, self._b = path.name, path.read_bytes()

    def getvalue(self):
        return self._b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "test_images"))
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--csv")
    a = ap.parse_args()
    torch.set_num_threads(4)
    rows, summary = [], []
    for folder in sorted(Path(a.dir).iterdir()):
        key = FOLDER_TO_MODULE.get(folder.name)
        if not key:
            continue
        meta = json.loads((MODELS / f"{key}.json").read_text())
        classes, positive = meta["classes"], meta["positive"]
        members = []
        zoom = None
        if meta.get("zoom"):
            from lump import second_look
            zoom = second_look(meta["zoom"])
        for sp in meta.get("members") or [{"file": f"{key}.pt", "arch": "efficientnet_b0", "img": 224}]:
            m = build_model(len(classes), arch=sp["arch"])
            m.load_state_dict(torch.load(MODELS / sp["file"], map_location="cpu"))
            members.append((m.eval(), make_eval_tf(sp["img"], sp.get("prep"))))
        thr = meta.get("threshold", 0.5)
        by_name = {c.lower().replace(" ", "_"): c for c in classes}
        per_class = defaultdict(lambda: [0, 0])
        tp = fn = tn = fp = 0
        for cdir in sorted(p for p in folder.iterdir() if p.is_dir()):
            true = by_name[cdir.name]
            for f in sorted(cdir.iterdir()):
                img = APP["read_upload"](Upload(f)); mp = APP["predict"](members, img, not a.no_tta)
                if zoom is not None:  # breast: same lump-finder step as the app
                    mp = zoom.blend(mp, float(zoom.read([img])[0][0]))
                probs = trust.decide(mp, meta)[0]
                pred = classes[int(probs.argmax())]
                risk = float(sum(probs[classes.index(c)] for c in positive))
                per_class[true][0] += pred == true; per_class[true][1] += 1
                is_cancer, flagged = true in positive, risk >= thr
                tp += is_cancer and flagged; fn += is_cancer and not flagged
                tn += (not is_cancer) and not flagged; fp += (not is_cancer) and flagged
                rows.append({"module": key, "file": f"{folder.name}/{cdir.name}/{f.name}", "true": true,
                             "predicted": pred, "confidence": round(float(probs.max()), 4),
                             "cancer_probability": round(risk, 4), "correct": pred == true})
        n_ok = sum(v[0] for v in per_class.values()); n = sum(v[1] for v in per_class.values())
        summary.append((MODULES[key]["title"], n_ok, n, tp, fn, tn, fp, dict(per_class)))
    print(f"{'Module':32s} {'Accuracy':>12s} {'Sensitivity':>12s} {'Specificity':>12s}  per-class correct")
    tot_ok = tot = 0
    for title, ok, n, tp, fn, tn, fp, pc in summary:
        tot_ok += ok; tot += n
        sens = f"{tp}/{tp+fn}" if tp + fn else "-"
        spec = f"{tn}/{tn+fp}" if tn + fp else "-"
        print(f"{title:32s} {ok:3d}/{n:<3d} {ok/n:5.0%} {sens:>12s} {spec:>12s}  " +
              ", ".join(f"{c} {v[0]}/{v[1]}" for c, v in pc.items()))
    print(f"{'Overall':32s} {tot_ok:3d}/{tot:<3d} {tot_ok/tot:5.0%}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
