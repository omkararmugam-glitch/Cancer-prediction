"""Print the README results tables (markdown) from models/*.json, leakage.json, group_cv.json and external.json.

usage: python tools/results_table.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import MODELS, MODULES  # noqa: E402

ARCH = {"efficientnet_b0": "B0", "efficientnet_b2": "B2"}


def j(name):
    f = MODELS / name
    return json.loads(f.read_text()) if f.exists() else {}


def pct(v):
    return "–" if v is None else f"{v:.1%}"


leak, cv, ext = j("leakage.json"), j("group_cv.json"), j("external.json")
print("| Module | Model | Old random split | Old model, leak-free part of old test | **New group split** | 95% CI (group bootstrap) | Cancer AUC | Sensitivity | Specificity | Alert threshold | Test images (groups) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for key, mod in MODULES.items():
    m = j(f"{key}.json"); L = leak.get(key, {})
    if not m:
        continue
    model = " + ".join(ARCH.get(x["arch"], x["arch"]) for x in m.get("members", [{"arch": m.get("arch", "efficientnet_b0")}]))
    old, clean = L.get("old_model_on_old_test", {}), L.get("old_model_on_clean_remnant", {})
    ci = m.get("test_ci", {})
    cl = f"{pct(clean.get('accuracy'))} (n={clean.get('n')})" if clean else "–"
    print(f"| {mod['title']} | {model} | {pct(old.get('accuracy'))} | {cl} | **{pct(m['test_accuracy'])}** | "
          f"{pct(ci.get('accuracy_95ci', [None])[0])}–{pct(ci.get('accuracy_95ci', [None, None])[1])} | {m['test_cancer_auc']:.3f} | "
          f"{pct(m['test_cancer_sensitivity'])} | {pct(m['test_cancer_specificity'])} | {m.get('threshold', 0.5):.2f} | "
          f"{m['n_test']} ({ci.get('test_groups', '–')}) |")
print()
print("| Module | Images | Near-copy groups | Old test images with a near-copy in training | Calibration error before → after | Answers given | Accuracy when answering |")
print("|---|---|---|---|---|---|---|")
for key, mod in MODULES.items():
    m = j(f"{key}.json"); L = leak.get(key, {}); c = m.get("calibration", {})
    if L:
        print(f"| {mod['title']} | {L['images']} | {L['groups']} | {pct(L['old_test_sharing_group_with_train'])} | "
              f"{c.get('test_ece_before', 0):.3f} → {c.get('test_ece_after', 0):.3f} | {pct(c.get('test_coverage'))} | "
              f"{pct(c.get('test_accuracy_when_answering'))} |")
if cv:
    print()
    print("| Module | 5-fold group CV accuracy | Macro F1 | Cancer AUC | Images |")
    print("|---|---|---|---|---|")
    for key, r in cv.items():
        f = lambda k: f"{r[k][0]:.1%} ± {r[k][1]:.1%}" if k != "cancer_auc_mean_sd" else f"{r[k][0]:.3f} ± {r[k][1]:.3f}"  # noqa: E731
        print(f"| {MODULES[key]['title']} | {f('accuracy_mean_sd')} | {f('macro_f1_mean_sd')} | {f('cancer_auc_mean_sd')} | {r['images']} |")
if ext:
    print()
    print("| Module | Outside dataset | Images | Cancer AUC outside (ours inside) | Sensitivity | Specificity |")
    print("|---|---|---|---|---|---|")
    for key, e in ext.items():
        print(f"| {MODULES[key]['title']} | [{e['dataset']}]({e['url']}) | {e['images']} | {e['cancer_auc']:.3f} ({e['internal_cancer_auc']:.3f}) | "
              f"{pct(e['sensitivity'])} | {pct(e['specificity'])} |")
