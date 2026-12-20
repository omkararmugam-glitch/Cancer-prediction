"""Figures for the paper (paper/figures/*.png) from the saved results in models/ and splits/.

usage: python tools/paper_figures.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from config import DATA, MODELS, MODULES, SPLITS  # noqa: E402

OUT = ROOT / "paper" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
J = lambda n: json.loads((MODELS / n).read_text())
SHORT = {"brain": "Brain MRI", "skin": "Skin dermoscopy", "breast": "Breast ultrasound", "lung": "Lung CT",
         "kidney": "Kidney CT", "lung_histo": "Lung tissue", "colon_histo": "Colon tissue", "oral": "Oral photos"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def fig_leakage():
    """Old random-split accuracy vs leak-free group-split accuracy (95% CI), one row per module."""
    leak = J("leakage.json")
    # single-source leak-free scores of the old lung CT and breast models (before the second source was added)
    single = {"lung": (0.755, 0.415, 0.957), "breast": (0.744, 0.607, 0.882)}
    rows = []
    for k in MODULES:
        m = J(f"{k}.json"); old = leak[k]["old_model_on_old_test"]["accuracy"]
        lo, hi = m["test_ci"]["accuracy_95ci"]
        rows.append((k, old, m["test_accuracy"], lo, hi))
    rows.sort(key=lambda r: r[1] - r[2])
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    for i, (k, old, new, lo, hi) in enumerate(rows):
        if k in single:
            s, slo, shi = single[k]
            ax.plot([slo, shi], [i - .18] * 2, color=ORANGE, lw=1.5, alpha=.5, solid_capstyle="round")
            ax.scatter(s, i - .18, s=34, color=ORANGE, zorder=3, edgecolor="white", linewidth=1)
            y = i + .18
        else:
            y = i
        ax.plot([lo, hi], [y, y], color=BLUE, lw=1.5, alpha=.5, solid_capstyle="round")
        ax.scatter(old, y, s=34, color=GREY, zorder=3, edgecolor="white", linewidth=1)
        ax.scatter(new, y, s=34, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
    ax.set_yticks(range(len(rows)), [SHORT[r[0]] for r in rows])
    ax.set_xlim(0.38, 1.01); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xlabel("Test accuracy")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=GREY, label="Old random split"),
         Line2D([], [], marker="o", ls="", color=ORANGE, label="Leak-free, one source"),
         Line2D([], [], marker="o", ls="", color=BLUE, label="Leak-free, final model (line: 95% CI)")]
    ax.legend(handles=h, loc="lower left", frameon=False, fontsize=8)
    save(fig, "fig1_leakage.png")


def fig_hospitals():
    """Cancer AUC at home vs on a hospital the model never saw."""
    ext = J("external.json")
    rows = [(SHORT[k], e["internal_cancer_auc"], e["cancer_auc"]) for k, e in ext.items()]
    fig, ax = plt.subplots(figsize=(6.3, 1.7))
    for i, (n, home, out) in enumerate(rows):
        ax.plot([out, home], [i, i], color=GRID, lw=2, zorder=1)
        ax.scatter(home, i, s=34, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
        ax.scatter(out, i, s=34, color=ORANGE, zorder=3, edgecolor="white", linewidth=1)
        ax.text(out - .01, i, f"{out:.2f}", ha="right", va="center", color=INK, fontsize=8)
        ax.text(home + .01, i, f"{home:.2f}", ha="left", va="center", color=INK, fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_xlim(.6, 1.06); ax.set_ylim(-.6, len(rows) - .4)
    ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xlabel("Cancer AUC")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="Home test set"),
                       Line2D([], [], marker="o", ls="", color=ORANGE, label="Unseen hospital")],
              loc="upper left", bbox_to_anchor=(0, 1.32), ncol=2, frameon=False, fontsize=8)
    save(fig, "fig3_hospitals.png")


def fig_abstain():
    """Accuracy vs share of images answered, as the "not sure" cut-off rises (test split)."""
    fig, ax = plt.subplots(figsize=(4.2, 3))
    for k, c, dy in (("brain", BLUE, .008), ("lung", ORANGE, -.018), ("breast", AQUA, -.012)):
        m = J(f"{k}.json")["calibration"]; rc = m["risk_coverage"]
        x = [r["coverage"] for r in rc]; y = [r["accuracy"] for r in rc]
        ax.plot(x, y, color=c, lw=2)
        ax.scatter(m["test_coverage"], m["test_accuracy_when_answering"], s=40, color=c, edgecolor="white", zorder=3)
        ax.annotate(f"{SHORT[k]}: answers {m['test_coverage']:.0%}, right {m['test_accuracy_when_answering']:.1%}",
                    (m["test_coverage"], m["test_accuracy_when_answering"]),
                    (m["test_coverage"] - .02, m["test_accuracy_when_answering"] + dy), color=INK, fontsize=7.5, va="center")
    ax.set_xlim(0.3, 1.02); ax.invert_xaxis()
    ax.text(.99, .845, "Dot: the cut-off chosen on validation", color=INK2, fontsize=7)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_xlabel("Images answered (rest: \u201cnot sure\u201d)"); ax.set_ylabel("Accuracy on answered images")
    save(fig, "fig4_abstain.png")


def fig_examples():
    """(a) a near-copy pair that crossed the old random split; (b) the chest CT brightness shortcut."""
    from near_dups import similarity, vector
    tr = [r["path"] for r in csv.DictReader(open(SPLITS / "random" / "lung_train.csv"))][:600]
    te = [r["path"] for r in csv.DictReader(open(SPLITS / "random" / "lung_test.csv"))][:60]
    A = np.stack([vector(DATA / p) for p in te]); B = np.stack([vector(DATA / p) for p in tr])
    S = similarity(A, B, rotations=False); S[S > .9999] = 0  # skip byte-identical
    i, j = np.unravel_index(S.argmax(), S.shape)
    normal = sorted((DATA / "chestct_raw/train/normal").glob("*"))[:1]
    cancer = sorted((DATA / "chestct_raw/train/adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib").glob("*"))[:1]
    ims = [(DATA / te[i], "Old test image"), (DATA / tr[j], f"Its training twin (NCC {min(S[i, j], .999):.3f})"),
           (normal[0], "Chest CT set: normal"), (cancer[0], "Chest CT set: cancer")]
    fig, axs = plt.subplots(1, 4, figsize=(6.6, 1.9))
    for ax, (p, t) in zip(axs, ims):
        im = Image.open(p).convert("L"); ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=7.5, color=INK); ax.axis("off")
        ax.text(.02, .02, f"mean {np.asarray(im).mean():.0f}", transform=ax.transAxes, color="white", fontsize=6.5)
    fig.text(.3, -.02, "(a) IQ-OTH/NCCD lung CT", ha="center", fontsize=8, color=INK2)
    fig.text(.72, -.02, "(b) a second lung CT source", ha="center", fontsize=8, color=INK2)
    save(fig, "fig2_examples.png")


if __name__ == "__main__":
    fig_leakage(); fig_hospitals(); fig_abstain(); fig_examples()
