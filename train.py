"""Fine-tune an ImageNet EfficientNet-B0 for one cancer module.

usage: python train.py brain --epochs 8
"""
import argparse, csv, json, time
import numpy as np, torch, torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, f1_score
from config import MODULES, DATA, MODELS, SPLITS
from common import build_model, make_eval_tf, train_tf

torch.set_num_threads(4)


class DS(torch.utils.data.Dataset):
    def __init__(self, key, split, tf):
        with open(SPLITS / f"{key}_{split}.csv") as f:  # key may carry a sub-folder, e.g. cv/lung_f0
            self.rows = [(r["path"], int(r["label"])) for r in csv.DictReader(f)]
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, y = self.rows[i]
        return self.tf(Image.open(DATA / p).convert("RGB")), y


@torch.no_grad()
def predict(model, loader):
    model.eval(); P, Y = [], []
    for x, y in loader:
        P.append(model(x).softmax(1)); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module", choices=MODULES)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weights", default=str(MODELS.parent.parent / "effb0.pth"))
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _b2 (keeps the existing model)")
    ap.add_argument("--ema", action="store_true", help="keep an exponential moving average of the weights and use it")
    ap.add_argument("--mix", action="store_true", help="MixUp/CutMix training (implies class-balanced sampling)")
    ap.add_argument("--strong", action="store_true", help="stronger augmentation for unseen scanners/cameras")
    ap.add_argument("--prep", default=None, choices=["equalize", "body"], help="extra preprocessing, stored in the model json")
    ap.add_argument("--balance", action="store_true",
                    help="draw training batches class-balanced (WeightedRandomSampler) instead of weighting the loss")
    ap.add_argument("--source-balance", action="store_true", help="with --balance/--mix: keep one large hospital from drowning small ones")
    ap.add_argument("--init", default=None, help="start from this model in models/ instead of ImageNet, e.g. skin.pt")
    ap.add_argument("--splits", default=None, help="split files to use instead of splits/{module}_*.csv, e.g. cv/lung_f0")
    a = ap.parse_args()
    m = MODULES[a.module]; classes = list(m["dirs"])
    # workers stay alive only for the training loader: 3 persistent loaders x 3 workers ran out of memory with B2
    mk = lambda s, tf, sh: torch.utils.data.DataLoader(DS(a.splits or a.module, s, tf), a.bs, shuffle=sh,
                                                       num_workers=3 if sh else 2, persistent_workers=sh)
    etf = make_eval_tf(a.img, a.prep)
    tr, va, te = mk("train", train_tf(a.module, a.img, a.prep, a.strong), True), mk("val", etf, False), mk("test", etf, False)

    counts = np.bincount([y for _, y in tr.dataset.rows], minlength=len(classes))
    w = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32)  # balance rare classes
    if a.mix:
        a.balance = True
    if a.balance:  # rare classes are seen more often, with fresh augmentations each time, instead of weighted
        sw = [1.0 / counts[y] for _, y in tr.dataset.rows]
        if a.source_balance:  # each hospital weighs like the square root of its size, with its own classes even
            from collections import Counter
            hosp = [p.split("/")[0] for p, _ in tr.dataset.rows]
            nh, nhc = Counter(hosp), Counter(zip(hosp, (y for _, y in tr.dataset.rows)))
            sw = [nh[h] ** 0.5 / nhc[h, y] for h, (_, y) in zip(hosp, tr.dataset.rows)]
        sampler = torch.utils.data.WeightedRandomSampler(sw, len(sw), replacement=True)
        tr = torch.utils.data.DataLoader(tr.dataset, a.bs, sampler=sampler, num_workers=3, persistent_workers=True)
        w = None
    model = build_model(len(classes), a.weights, a.arch).to(memory_format=torch.channels_last)  # ~1.4x faster on CPU
    if a.init:
        model.load_state_dict(torch.load(MODELS / a.init, map_location="cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tr), pct_start=0.15)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    if a.mix:  # Zhang et al. 2018 / Yun et al. 2019: blends two training images and their labels
        from timm.data import Mixup
        from timm.loss import SoftTargetCrossEntropy
        mixer = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0, prob=0.6, switch_prob=0.5, label_smoothing=0.05, num_classes=len(classes))
        soft = SoftTargetCrossEntropy()
    ema = None
    if a.ema:  # Polyak averaging; the averaged weights are evaluated and saved
        from timm.utils import ModelEmaV3
        ema = ModelEmaV3(model, decay=0.998)

    best, hist = -1, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0
        for x, y in tr:
            opt.zero_grad()
            if a.mix and len(y) % 2 == 0:
                xm, ym = mixer(x, y); loss = soft(model(xm), ym)
            else:
                loss = crit(model(x), y)
            loss.backward(); opt.step(); sched.step()
            if ema is not None:
                ema.update(model)
            tot += loss.item() * len(y)
        evm = ema.module if ema is not None else model
        p, y = predict(evm, va)
        f1 = f1_score(y, p.argmax(1), average="macro")
        hist.append({"epoch": ep + 1, "loss": tot / len(tr.dataset), "val_acc": accuracy_score(y, p.argmax(1)), "val_f1": f1})
        print(f"[{a.module}] ep{ep+1} loss {hist[-1]['loss']:.3f} val_acc {hist[-1]['val_acc']:.3f} f1 {f1:.3f} {time.time()-t0:.0f}s", flush=True)
        if f1 > best:
            best = f1; torch.save(evm.state_dict(), MODELS / f"{a.module}{a.tag}.pt")

    model.load_state_dict(torch.load(MODELS / f"{a.module}{a.tag}.pt"))
    pv, yv = predict(model, va)
    p, y = predict(model, te); yh = p.argmax(1)
    pos = [classes.index(c) for c in m["positive"]]
    ybin, pbin = np.isin(y, pos), p[:, pos].sum(1)
    metrics = {
        "arch": a.arch, "img": a.img, "prep": a.prep, "strong_aug": a.strong, "ema": a.ema, "mix": a.mix, "epochs": a.epochs, "classes": classes, "positive": m["positive"],
        "n_train": len(tr.dataset), "n_val": len(va.dataset), "n_test": len(te.dataset),
        "test_accuracy": accuracy_score(y, yh), "test_macro_f1": f1_score(y, yh, average="macro"),
        "test_cancer_auc": roc_auc_score(ybin, pbin),
        "test_cancer_sensitivity": float(((pbin >= .5) & ybin).sum() / ybin.sum()),
        "test_cancer_specificity": float(((pbin < .5) & ~ybin).sum() / (~ybin).sum()),
        "confusion_matrix": confusion_matrix(y, yh).tolist(),
        "report": classification_report(y, yh, target_names=classes, output_dict=True),
        "history": hist,
    }
    json.dump(metrics, open(MODELS / f"{a.module}{a.tag}.json", "w"), indent=1)
    np.savez(MODELS / f"{a.module}{a.tag}_probs.npz", val=pv, val_y=yv, test=p, test_y=y)  # for ensembling
    print(json.dumps({k: v for k, v in metrics.items() if k.startswith("test")}, indent=1))


if __name__ == "__main__":
    main()
