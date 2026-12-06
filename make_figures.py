"""Q1 paper figures — all numbers VERIFIED from the Step 3 log
(~/workspace/Q1_Step3_Next_Ready_2026-12-05.md) and the handover.
No number is invented: every value below is copied from a handoff-verified
cell output. YOLO11 ACDC/ExDark Brier/D-ECE/LaECE and tercile values are
NOT plotted (they were read only from small screenshots, never verified).
Reliability diagrams are NOT built here: per-bin data lives only in the
Kaggle seeds-results datasets (reliability_<det>.csv), not locally.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.expanduser("~/workspace/Q1_Paper/figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "figure.dpi": 150,
})

SETS = ["BDD 10k\nNight+Rain", "ACDC val", "ExDark"]
METHODS = ["raw", "platt-day", "isotonic-day", "T+b"]
MCOL = {"raw": "#7f7f7f", "platt-day": "#2c7fb8", "isotonic-day": "#41b6c4", "T+b": "#d73027"}

# ECE (15 bins), verified from calibration + seeds cells.
ECE = {
    "YOLO11": {
        "BDD 10k\nNight+Rain": {"raw": 0.0429, "platt-day": 0.0069, "isotonic-day": 0.0075, "T+b": 0.0113},
        "ACDC val": {"raw": 0.0120, "platt-day": 0.0468, "isotonic-day": 0.0464, "T+b": 0.0464},
        "ExDark": {"raw": 0.0057, "platt-day": 0.0364, "isotonic-day": 0.0364, "T+b": 0.0404},
    },
    "RT-DETR-L": {
        "BDD 10k\nNight+Rain": {"raw": 0.0590, "platt-day": 0.0032, "isotonic-day": 0.0019, "T+b": 0.0061},
        "ACDC val": {"raw": 0.0707, "platt-day": 0.0166, "isotonic-day": 0.0167, "T+b": 0.0164},
        "ExDark": {"raw": 0.0622, "platt-day": 0.0144, "isotonic-day": 0.0141, "T+b": 0.0193},
    },
    "Faster R-CNN": {
        "BDD 10k\nNight+Rain": {"raw": 0.1338, "platt-day": 0.0162, "isotonic-day": 0.0157, "T+b": 0.0398},
        "ACDC val": {"raw": 0.2215, "platt-day": 0.1059, "isotonic-day": 0.1057, "T+b": 0.1066},
        "ExDark": {"raw": 0.1806, "platt-day": 0.0746, "isotonic-day": 0.0745, "T+b": 0.0969},
    },
}

# mAP@50, verified.
MAP50 = {
    "YOLO11": [0.3458, 0.2630, 0.7039],
    "RT-DETR-L": [0.3943, 0.2841, 0.7967],
    "Faster R-CNN": [0.4182, 0.3395, 0.7200],
    "YOLOv10m (FT)": [0.3946, 0.1939, 0.1613],
}
MAP5095 = {
    "YOLO11": [0.1794, None, None],
    "RT-DETR-L": [0.2090, 0.1540, 0.4558],
    "Faster R-CNN": [0.2124, 0.1800, 0.3945],
}

# Risk-coverage (raw ranking): precision of the covered highest-confidence subset.
COV_FRACS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
RISK = {
    "YOLO11": None,  # not verified for YOLO11 (small screenshots only) — omitted
    "RT-DETR-L": {
        "BDD 10k": [0.3051, 0.1283, 0.0761, 0.0557, 0.0439, 0.0396],
        "ACDC": [0.1850, 0.0699, 0.0439, 0.0322, 0.0254, 0.0230],
        "ExDark": [0.1467, 0.0505, 0.0305, 0.0219, 0.0178, 0.0153],
    },
    "Faster R-CNN": {
        "BDD 10k": [0.8787, 0.5448, 0.3774, 0.2870, 0.2318, 0.2112],
        "ACDC": [0.6966, 0.4411, 0.2966, 0.2216, 0.1778, 0.1614],
        "ExDark": [0.8628, 0.4410, 0.2818, 0.2069, 0.1638, 0.1483],
    },
}

# Bootstrap seed-1 95% CIs for (baseline ECE - T+b ECE), verified.
# Positive CI = T+b significantly better. RT-DETR + FRCNN complete; YOLO11
# seed-1 CIs are incomplete in the record (BDD vs raw / vs platt-day only),
# so YOLO11 is shown in the table, not in this forest plot.
BOOT = [
    ("RT-DETR-L", "BDD 10k", "vs raw", 0.0528, 0.0525, 0.0532),
    ("RT-DETR-L", "BDD 10k", "vs Platt-day", -0.0029, -0.0033, -0.0026),
    ("RT-DETR-L", "ACDC", "vs raw", 0.0543, 0.0533, 0.0552),
    ("RT-DETR-L", "ACDC", "vs Platt-day", 0.0002, -0.0001, 0.0005),
    ("RT-DETR-L", "ExDark", "vs raw", 0.0429, 0.0425, 0.0433),
    ("RT-DETR-L", "ExDark", "vs Platt-day", -0.0049, -0.0051, -0.0048),
    ("Faster R-CNN", "BDD 10k", "vs raw", 0.0940, 0.0935, 0.0945),
    ("Faster R-CNN", "BDD 10k", "vs Platt-day", -0.0236, -0.0248, -0.0223),
    ("Faster R-CNN", "ACDC", "vs raw", 0.1149, 0.1128, 0.1170),
    ("Faster R-CNN", "ACDC", "vs Platt-day", -0.0007, -0.0019, 0.0003),
    ("Faster R-CNN", "ExDark", "vs raw", 0.0836, 0.0829, 0.0844),
    ("Faster R-CNN", "ExDark", "vs Platt-day", -0.0223, -0.0226, -0.0220),
]

# Failure analysis: ECE raw / T+b by brightness tercile, verified (RT-DETR, FRCNN).
TERC = {
    "RT-DETR-L": {
        "BDD 10k": {"dark": (0.0565, 0.0062), "mid": (0.0638, 0.0081), "bright": (0.0640, 0.0042)},
        "ACDC": {"dark": (0.0559, 0.0129), "mid": (0.0634, 0.0156), "bright": (0.0742, 0.0171)},
        "ExDark": {"dark": (0.0591, 0.0180), "mid": (0.0669, 0.0218), "bright": (0.0657, 0.0202)},
    },
    "Faster R-CNN": {
        "BDD 10k": {"dark": (0.1332, 0.0443), "mid": (0.1422, 0.0447), "bright": (0.1237, 0.0130)},
        "ACDC": {"dark": (0.1687, 0.0873), "mid": (0.1799, 0.0929), "bright": (0.2326, 0.1104)},
        "ExDark": {"dark": (0.1693, 0.0919), "mid": (0.1880, 0.1006), "bright": (0.2034, 0.1063)},
    },
}


def fig_ece():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    x = np.arange(len(SETS))
    w = 0.2
    for ax, det in zip(axes, ["YOLO11", "RT-DETR-L", "Faster R-CNN"]):
        for i, m in enumerate(METHODS):
            vals = [ECE[det][s][m] for s in SETS]
            ax.bar(x + (i - 1.5) * w, vals, w, label=m, color=MCOL[m])
            for xi, v in zip(x + (i - 1.5) * w, vals):
                if v >= 0.02:  # small bars stay unlabelled (exact values are in Table 2)
                    ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_title(det)
        ax.set_xticks(x)
        ax.set_xticklabels(SETS)
        ax.set_ylim(0, 0.26)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("ECE (15 bins)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Calibration error by test set and detector (lower is better)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_ece.png"), bbox_inches="tight")
    plt.close(fig)


def fig_map():
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(SETS))
    w = 0.2
    dets = ["YOLO11", "RT-DETR-L", "Faster R-CNN", "YOLOv10m (FT)"]
    cols = {"YOLO11": "#2c7fb8", "RT-DETR-L": "#41b6c4", "Faster R-CNN": "#d73027",
            "YOLOv10m (FT)": "#7f7f7f"}
    for i, det in enumerate(dets):
        vals = MAP50[det]
        ax.bar(x + (i - 1.5) * w, vals, w, label=det, color=cols[det])
        for xi, v in zip(x + (i - 1.5) * w, vals):
            ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(SETS)
    ax.set_ylabel("mAP@50")
    ax.set_ylim(0, 0.9)
    ax.set_title("Detection accuracy by test set and detector (mAP@50, raw-confidence ranking)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_map.png"), bbox_inches="tight")
    plt.close(fig)


def fig_risk():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    cols = {"RT-DETR-L": "#2c7fb8", "Faster R-CNN": "#d73027"}
    for ax, s in zip(axes, ["BDD 10k", "ACDC", "ExDark"]):
        for det in ["RT-DETR-L", "Faster R-CNN"]:
            ax.plot(COV_FRACS, RISK[det][s], marker="o", label=det, color=cols[det])
        ax.set_title(s)
        ax.set_xlabel("Coverage fraction")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Precision of covered subset")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Risk-coverage curves (raw-confidence ranking; higher is better)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_risk_coverage.png"), bbox_inches="tight")
    plt.close(fig)


def fig_forest():
    labels = [f"{d}\n{s}\n{c}" for d, s, c, _, _, _ in BOOT]
    means = [m for _, _, _, m, _, _ in BOOT]
    los = [lo for _, _, _, _, lo, _ in BOOT]
    his = [hi for _, _, _, _, _, hi in BOOT]
    y = np.arange(len(labels))
    colors = ["#1a9850" if lo > 0 else "#d73027" if hi < 0 else "#7f7f7f"
              for lo, hi in zip(los, his)]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.axvline(0, color="black", linewidth=1)
    for yi, (m, lo, hi, c) in enumerate(zip(means, los, his, colors)):
        ax.plot([lo, hi], [yi, yi], color=c, linewidth=2)
        ax.plot(m, yi, "o", color=c, markersize=5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Baseline ECE - T+b ECE  (seed 1, 1,000 bootstrap resamples; positive = T+b better)")
    ax.set_title("Bootstrap 95% CIs: T+b vs baselines (RT-DETR-L and Faster R-CNN)")
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_bootstrap_ci.png"), bbox_inches="tight")
    plt.close(fig)


def fig_tercile():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    tercs = ["dark", "mid", "bright"]
    x = np.arange(len(tercs))
    w = 0.35
    for ax, det in zip(axes, ["RT-DETR-L", "Faster R-CNN"]):
        for si, s in enumerate(["BDD 10k", "ACDC", "ExDark"]):
            raw = [TERC[det][s][t][0] for t in tercs]
            tb = [TERC[det][s][t][1] for t in tercs]
            # grouped: raw solid, T+b hatched, offset per set
            off = (si - 1) * 0.22
            ax.bar(x + off - 0.09, raw, 0.18, label=f"{s} raw" if det == "RT-DETR-L" else None,
                   color="#7f7f7f")
            ax.bar(x + off + 0.09, tb, 0.18, label=f"{s} T+b" if det == "RT-DETR-L" else None,
                   color="#d73027", hatch="//")
        ax.set_title(det)
        ax.set_xticks(x)
        ax.set_xticklabels(tercs)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("ECE by brightness tercile")
    axes[0].legend(loc="upper left", fontsize=7, ncol=2)
    fig.suptitle("Failure analysis: ECE by brightness tercile (raw vs T+b; lower is better)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_tercile.png"), bbox_inches="tight")
    plt.close(fig)


def fig_method():
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    boxes = [
        (0.3, 1.2, 1.9, 1.6, "Detector\nconfidence p\n+ brightness b"),
        (2.9, 1.2, 1.9, 1.6, "logit(p)\nz = (b - mean)/std"),
        (5.5, 2.3, 1.9, 1.2, "Temperature\nlogT = a0 + a1·z"),
        (5.5, 0.5, 1.9, 1.2, "Bias\nb = c0 + c1·z"),
        (8.1, 1.2, 1.6, 1.6, "Calibrated\nconfidence\nsigmoid((logit+b)/T)"),
    ]
    for x0, y0, w, h, t in boxes:
        ax.add_patch(plt.Rectangle((x0, y0), w, h, fill=False, edgecolor="#2c7fb8", linewidth=1.5))
        ax.text(x0 + w / 2, y0 + h / 2, t, ha="center", va="center", fontsize=9)
    for (x0, y0, x1, y1) in [(2.2, 2.0, 2.9, 2.0), (4.8, 2.5, 5.5, 2.8), (4.8, 1.5, 5.5, 1.2),
                             (7.4, 2.9, 8.1, 2.4), (7.4, 1.1, 8.1, 1.6)]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="#2c7fb8", lw=1.5))
    ax.text(5, 3.7, "T+b: brightness-conditioned temperature and bias (fitted on synthetic night, L2-regularised)",
            ha="center", fontsize=10, fontweight="bold")
    ax.text(5, 0.15, "Day-strict images fit Platt-day / Isotonic-day. Synthetic night fits Temperature and T+b.",
            ha="center", fontsize=9, style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_method.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_ece()
    fig_map()
    fig_risk()
    fig_forest()
    fig_tercile()
    fig_method()
    for f in sorted(os.listdir(OUT)):
        print(f, os.path.getsize(os.path.join(OUT, f)), "bytes")
    print("FIGURES DONE")


def fig_methodology():
    """Proposed methodology pipeline (Figure 7)."""
    import matplotlib.patches as mpatches
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    # main vertical flow, x centre 5
    stages = [
        (5.9, "1. Data — BDD100K day images\n(day-strict filter: 346  |  synthetic night: 976)"),
        (4.9, "2. Fine-tune — YOLOv10m on day-only\n(best_day_only.pt)"),
        (3.9, "3. Predict — 5 sets, 13,453 images\n(YOLOv10m FT + YOLO11 / RT-DETR-L / Faster R-CNN, COCO weights)"),
        (2.9, "4. Match — greedy, IoU >= 0.5, same class\n(TP / FP per detection, IoU recorded)"),
        (1.9, "5. Calibrate — Platt / Isotonic on day-strict\nTemperature + T+b on synthetic night"),
        (0.9, "6. Evaluate — ECE, AUROC, mAP, Brier, D-ECE, LaECE\nrisk-coverage, failure analysis | bootstrap: 3 seeds x 1,000"),
    ]
    for y, t in stages:
        ax.add_patch(mpatches.FancyBboxPatch((1.2, y - 0.38), 7.6, 0.76,
                     boxstyle="round,pad=0.05", fill=False,
                     edgecolor="#2c7fb8", linewidth=1.5))
        ax.text(5.0, y, t, ha="center", va="center", fontsize=9)
    for y0, y1 in [(5.52, 5.28), (4.52, 4.28), (3.52, 3.28), (2.52, 2.28), (1.52, 1.28)]:
        ax.annotate("", xy=(5.0, y1), xytext=(5.0, y0),
                    arrowprops=dict(arrowstyle="->", color="#2c7fb8", lw=1.5))
    ax.text(5, 6.7, "Proposed methodology: from day images to a validated calibration decision",
            ha="center", fontsize=10, fontweight="bold")
    ax.text(5, 0.15, "Test sets: BDD100K 10k Night+Rain (4,381)  |  ACDC val (406)  |  ExDark (7,344)",
            ha="center", fontsize=9, style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig7_methodology.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__" and os.environ.get("FIG7"):
    fig_methodology()
    print("fig7 done")


def fig_reliability():
    """Reliability diagrams, BDD 10k, one panel per detector (Figure 8)."""
    import csv
    from collections import defaultdict
    rows = defaultdict(list)
    with open("reliability_bdd_rows.csv") as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
    rdr = csv.DictReader(lines)
    for r in rdr:
        rows[(r["detector"], r["method"])].append((float(r["mean_conf"]), float(r["accuracy"])))
    dets = [("yolo11", "YOLO11"), ("rtdetr", "RT-DETR-L"), ("frcnn", "Faster R-CNN")]
    methods = [("raw", "Raw", "#c0392b", "o"),
               ("platt-day", "Platt-day", "#2c7fb8", "s"),
               ("T+b", "T+b (ours)", "#27ae60", "^")]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.4), sharey=True)
    for ax, (det, title) in zip(axes, dets):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
        for m, label, color, marker in methods:
            pts = sorted(rows[(det, m)])
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    color=color, marker=marker, ms=4, lw=1.5, label=label)
        ax.set_title(title)
        ax.set_xlabel("Mean confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Reliability diagrams — BDD100K 10k Night+Rain (15 bins)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT, "fig8_reliability.png"), bbox_inches="tight")
    plt.close(fig)
