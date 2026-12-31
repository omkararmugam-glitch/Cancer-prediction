"""Leakage-free re-split: keep near-copies of the same patient, scan or tissue tile on one side of the split.

For every module the image pool stays exactly the one used before (the files listed in the old random
splits), so old and new scores compare like for like. Steps:

1. Group images whose 64x64 normalised cross-correlation is >= 0.95 (tools/near_dups.py), chaining
   neighbours, so the slices of one CT scan end up in one group. Rotated/flipped copies count for
   the LC25000 tissue tiles, which were made by rotating and flipping 250 originals per class.
2. Merge in published group lists where they exist:
   - LC25000: the original-tile `group_id` from LC25000-clean (Batchkala, Li & Rittscher, MICCAI DEMI 2024).
   - Kidney CT: the `pseudo_scan_group` from hossaincse/CT-Kidney-Group-Disjoint-Split.
3. Split groups 80/10/10 with StratifiedGroupKFold (seed 42): no group is in two splits.

The old random splits are kept in splits/random/. Writes splits/{key}_{train,val,test}.csv,
splits/{key}_groups.csv and the leakage audit in models/leakage.json.

usage: python tools/group_split.py [module ...]   (needs ../data and, for step 2, ../ext)
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from config import DATA, MODELS, MODULES, SPLITS  # noqa: E402
from near_dups import groups, similarity, vector  # noqa: E402

EXT = ROOT.parent / "ext"
THRESHOLD = 0.95
ROTATE = {"lung_histo", "colon_histo"}
SPLIT_NAMES = ("train", "val", "test")


def read(path):
    return list(csv.DictReader(open(path)))


def external_links(key, paths):
    """(i, j) pairs that a published group list says belong together."""
    tag, ext_name = {}, None
    if key in ROTATE:
        f = EXT / "LC25000-clean/kaggle/lc25000_image_groups.csv"
        if f.exists():
            g = {r["filename"]: (r["label"], r["group_id"]) for r in read(f)}
            tag = {i: g.get(Path(p).name) for i, p in enumerate(paths)}
        tag.update({i: ("lunghist", Path(p).stem.split("_")[0]) for i, p in enumerate(paths) if "lunghist_raw" in p})  # patient ids
        tag.update({i: ("wsss", Path(p).stem.split("-")[0]) for i, p in enumerate(paths) if "wsss_raw" in p})  # slide ids
        tag.update({i: ("tcga", Path(p).stem[:7]) for i, p in enumerate(paths) if "tcga_raw" in p})  # hospital code: one hospital, one split
    elif key == "breast":  # BUS-BRA ships real patient ids: bus_0001-l and bus_0001-r are one patient
        tag = {i: ("busbra", Path(p).stem.split("-")[0]) for i, p in enumerate(paths) if "busbra_raw" in p}
        # BUS-UCLM file names start with a patient code (ALWI_000.png): one group per patient
        tag.update({i: ("busuclm", Path(p).stem.split("_")[0]) for i, p in enumerate(paths) if "busuclm_raw" in p})
        tag.update({i: ("bcmid", Path(p).stem.split("_")[0]) for i, p in enumerate(paths) if "bcmid_raw" in p})
        # BUSI-WHU: 10076-1 ... 10076-5 are one patient; plain numbers (00349) carry no id, but neighbours are often
        # the same lesion, so runs of 10 numbers stay together
        for i, p in enumerate(paths):
            if "whu_raw" in p:
                s = Path(p).stem
                tag[i] = ("whu", s.split("-")[0]) if "-" in s else ("whu-run", int(s) // 10)
            for src in ("uscases_raw", "buscotweb_raw", "tuhd_raw", "us3m_raw"):  # names start with p{patient id}_
                if src in p:
                    tag[i] = (src, Path(p).stem.split("_")[0])
        ext_name = "BUS-BRA, BUS-UCLM, BCMID, BUS-CoT, US3M and BUSI-WHU patient ids (or runs of neighbouring file numbers)"
    elif key == "oral":  # no patient ids; neighbouring numbers (2-101, 2-102) are often one patient: runs of 10 stay together
        for i, p in enumerate(paths):
            if "oralmd_raw" in p:
                c, n = Path(p).stem.split("-")[:2]
                tag[i] = ("oralmd", c, int(n) // 10)
            elif "oraltrid_raw" in p:  # OLK-n99
                c, n = Path(p).stem.split("-n")
                tag[i] = ("oraltrid", c, int(n) // 10)
            elif "photomoci_raw" in p:  # d{photo date}_...: one clinic day stays together, undated photos form one group
                tag[i] = ("photomoci", Path(p).stem.split("_")[0])
        ext_name = "clinic day (PhotoMOCI) or runs of 10 neighbouring file numbers"
    elif key == "lung":  # Chennai files carry no patient id, but one scan is saved as consecutive numbers: a run ends at a gap > 2
        import re
        series = {}
        for i, p in enumerate(paths):
            if "birlung_raw" in p:
                n = Path(p).stem; d = [int(v) for v in re.findall(r"\d+", n)]
                series.setdefault((Path(p).parent.name, n.startswith("IMG")), []).append((d[0], i))
        for s, items in series.items():
            run, last = 0, None
            for num, i in sorted(items):
                run += last is not None and num - last > 2; last = num
                tag[i] = ("birlung", *s, run)
        # patient ids: A0014_..., LUNG1-278_..., LNDb-0114_..., m018_...
        tag.update({i: (p.split("/")[0], Path(p).stem.split("_")[0]) for i, p in enumerate(paths)
                    if p.split("/")[0] in ("dx_raw", "nsclc_raw", "lndb_raw", "msd_raw")})
        ext_name = "patient ids (China, Netherlands, Portugal, MSD)"
    elif key == "skin":  # names start with the ISIC lesion id: all photos of one lesion stay together
        tag = {i: (p.split("/")[0], Path(p).stem.split("_")[0]) for i, p in enumerate(paths) if "bcn_raw" in p or "milk_raw" in p}
        tag.update({i: ("pad", *Path(p).stem.split("_")[:2]) for i, p in enumerate(paths) if "pad_raw" in p})  # PAT_241_...: patient 241
        ext_name = "lesion ids (BCN20000, MILK10k), patient ids (PAD-UFES)"
    elif key == "kidney":
        f = EXT / "CT-Kidney-Group-Disjoint-Split/split.csv"
        if f.exists():
            g = {r["image_id"]: r["pseudo_scan_group"] for r in read(f)}
            tag = {i: g.get("/".join(Path(p).parts[-2:])) for i, p in enumerate(paths)}
        tag.update({i: ("kits", Path(p).stem.split("_")[0]) for i, p in enumerate(paths) if "kits_raw" in p})  # patient ids
        tag.update({i: ("kits23", Path(p).stem.split("_")[1]) for i, p in enumerate(paths) if "kits23_raw" in p})
    first, links = {}, []
    for i, t in tag.items():
        if t is None:
            continue
        if t in first:
            links.append((first[t], i))
        else:
            first[t] = i
    return links, (ext_name or ("published list" if tag else None))


def leak_rate(V, labels_split, rotate):
    """Share of test images with a near-copy (NCC >= THRESHOLD) in train."""
    tr = np.array([s == "train" for s in labels_split]); te = np.array([s == "test" for s in labels_split])
    S = similarity(V[te], V[tr], rotate)
    return float((S.max(1) >= THRESHOLD).mean()), te, S.max(1) >= THRESHOLD


def main(keys):
    (SPLITS / "random").mkdir(exist_ok=True)
    audit_path = MODELS / "leakage.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    for key in keys:
        for s in SPLIT_NAMES:  # keep the old random split once, never overwrite it
            if not (SPLITS / "random" / f"{key}_{s}.csv").exists():
                shutil.copy(SPLITS / f"{key}_{s}.csv", SPLITS / "random" / f"{key}_{s}.csv")
        old = {s: read(SPLITS / "random" / f"{key}_{s}.csv") for s in SPLIT_NAMES}
        rows = [r for s in SPLIT_NAMES for r in old[s]]
        old_split = [s for s in SPLIT_NAMES for _ in old[s]]
        # images added to a module after the random split (e.g. a second lung CT source) join the pool here,
        # md5-deduplicated; they were in no old split
        import hashlib
        seen = {hashlib.md5((DATA / r["path"]).read_bytes()).hexdigest() for r in rows}
        known = {r["path"] for r in rows}
        for label, (cls, dirs) in enumerate(MODULES[key]["dirs"].items()):
            for d in dirs:
                # only whole new sources join; a folder already sampled before (LC25000 kept 1,000 of 5,000
                # per class) stays at its old sample
                if not (DATA / d).exists() or any(p.startswith(d + "/") for p in known):
                    continue
                for f in sorted((DATA / d).iterdir()):
                    rel = str(f.relative_to(DATA))
                    if f.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"} or rel in known:
                        continue
                    h = hashlib.md5(f.read_bytes()).hexdigest()
                    if h not in seen:
                        seen.add(h); known.add(rel)
                        rows.append({"path": rel, "label": str(label)}); old_split.append("added")
        paths = [r["path"] for r in rows]; y = np.array([int(r["label"]) for r in rows])
        with ThreadPoolExecutor(8) as ex:
            V = np.stack(list(ex.map(lambda p: vector(DATA / p), paths)))
        rot = key in ROTATE
        links, ext_name = external_links(key, paths)
        thr = THRESHOLD
        if key == "skin" and ext_name:
            # round lesions on plain skin look alike at 64x64, so 0.95 chains thousands of unrelated lesions together. The
            # Barcelona and MILK10k photos carry lesion ids; only near-identical pictures (0.998) are linked beyond those
            old = np.array([i for i, p in enumerate(paths) if "bcn_raw" not in p and "milk_raw" not in p])
            go = groups(V[old], THRESHOLD, rot, [])
            links += [(int(old[k]), int(old[i])) for i, k in enumerate(go) if k != i]; thr = 0.998
        g = groups(V, thr, rot, links)
        _, g = np.unique(g, return_inverse=True)

        # LC25000 copies are not all caught by NCC (crops/zoom), so also count published-group leaks
        old_rate, old_te_mask, old_leaky = leak_rate(V, old_split, rot)
        tr_groups = {g[i] for i, s in enumerate(old_split) if s == "train"}
        old_group_leak = float(np.mean([g[i] in tr_groups for i, s in enumerate(old_split) if s == "test"]))

        sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
        # a source with no usable patient or date info is one big group (PhotoMOCI's undated photos): keep it in training,
        # otherwise it would fill the whole test split
        big = np.isin(g, [k for k, c in zip(*np.unique(g, return_counts=True)) if key == "oral" and c > 100])
        free = np.flatnonzero(~big)
        folds = [free[te] for _, te in sgkf.split(np.zeros(len(free)), y[free], g[free])]
        new_split = np.array(["train"] * len(y), dtype=object)
        new_split[folds[0]] = "test"; new_split[folds[1]] = "val"
        for s in SPLIT_NAMES:
            with open(SPLITS / f"{key}_{s}.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(("path", "label"))
                w.writerows((paths[i], int(y[i])) for i in np.flatnonzero(new_split == s))
        with open(SPLITS / f"{key}_groups.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(("path", "group"))
            w.writerows(zip(paths, map(int, g)))
        new_rate, _, _ = leak_rate(V, list(new_split), rot)
        # which old-test images were 'clean' (no near-copy and no shared group in old train): used to
        # score the old models on the part of the old test set that did not leak
        clean_old_test = [paths[i] for k, i in enumerate(np.flatnonzero(old_te_mask))
                          if not old_leaky[k] and g[i] not in tr_groups]
        sizes = np.bincount(g)
        keep = {k: v for k, v in audit.get(key, {}).items() if k.startswith("old_model_")}
        audit[key] = {**keep, "added_after_random_split": old_split.count("added"),
            "images": len(y), "groups": int(len(sizes)), "largest_group": int(sizes.max()),
            "threshold_ncc": THRESHOLD, "rotations_checked": rot, "published_groups": ext_name,
            "old_test_with_near_copy_in_train": round(old_rate, 4),
            "old_test_sharing_group_with_train": round(old_group_leak, 4),
            "new_test_with_near_copy_in_train": round(new_rate, 4),
            "split_sizes": {s: int((new_split == s).sum()) for s in SPLIT_NAMES},
            "old_test_clean": clean_old_test,
        }
        print(f"{key:12s} {len(y)} images -> {len(sizes)} groups (largest {sizes.max()}); old test leaking "
              f"{old_group_leak:.1%} (near-copy {old_rate:.1%}); new {new_rate:.1%}; sizes {audit[key]['split_sizes']}",
              flush=True)
        audit_path.write_text(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODULES))
