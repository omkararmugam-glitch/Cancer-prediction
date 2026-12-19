"""Pool each dataset's images and write stratified 80/10/10 train/val/test CSV splits."""
import csv, hashlib, random
from config import MODULES, DATA, SPLITS

EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS.mkdir(exist_ok=True)
for key, m in MODULES.items():
    rng = random.Random(42)
    rows = {"train": [], "val": [], "test": []}
    seen = set()  # drop exact duplicate images so they cannot leak across splits
    for label, (cls, dirs) in enumerate(m["dirs"].items()):
        files = []
        for p in sorted(p for d in dirs if (DATA / d).exists() for p in (DATA / d).iterdir() if p.suffix.lower() in EXT):
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h not in seen:
                seen.add(h); files.append(p)
        rng.shuffle(files)
        n = len(files); a, b = int(n * .8), int(n * .9)
        for split, part in (("train", files[:a]), ("val", files[a:b]), ("test", files[b:])):
            rows[split] += [(str(p.relative_to(DATA)), label) for p in part]
        print(f"{key:7s} {cls:12s} {n}")
    for split, r in rows.items():
        with open(SPLITS / f"{key}_{split}.csv", "w", newline="") as f:
            csv.writer(f).writerows([("path", "label")] + r)
