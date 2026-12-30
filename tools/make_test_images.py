"""Refill samples/ (2 per class) and test_images/ (10 per class) from the CURRENT test split, so every image
offered in the app as "never seen in training" really is held out under the leakage-free group split.

usage: python tools/make_test_images.py [module ...]   (needs ../data)
"""
import csv
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import DATA, MODULES, NO_REDISTRIBUTE, SPLITS  # noqa: E402

FOLDER = {"brain": "brain_mri", "skin": "skin_lesion", "breast": "breast_ultrasound", "lung": "lung_ct",
          "kidney": "kidney_ct", "lung_histo": "lung_histopathology", "colon_histo": "colon_histopathology", "oral": "oral_photo"}


def slug(c):
    return c.lower().replace(" ", "_")


def main():
    rng = random.Random(0)
    for key, mod in MODULES.items():
        if len(sys.argv) > 1 and key not in sys.argv[1:]:
            continue
        classes = list(mod["dirs"])
        rows = list(csv.DictReader(open(SPLITS / f"{key}_test.csv")))
        for d in (ROOT / "samples" / key, ROOT / "test_images" / FOLDER[key]):
            shutil.rmtree(d, ignore_errors=True)
        for ci, c in enumerate(classes):
            files = sorted(r["path"] for r in rows if int(r["label"]) == ci and not r["path"].startswith(NO_REDISTRIBUTE))
            rng.shuffle(files)
            for j, p in enumerate(files[:2], 1):
                dst = ROOT / "samples" / key / f"{slug(c)}_{j}{Path(p).suffix.lower()}"
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(DATA / p, dst)
            for p in files[:10]:
                dst = ROOT / "test_images" / FOLDER[key] / ("pre-cancer" if c == "Pre-cancer" else slug(c)) / Path(p).name.replace(" ", "_")
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(DATA / p, dst)
        print(key, "done")


if __name__ == "__main__":
    main()
