# Sequel diagnosis cell 03 - EXP 2: glare / bright-spot confounders (run THIRD, one time)
# Question: does mean image brightness mislead the temperature on real night because
# dark images contain bright spots (headlights, lamps, reflections)?
# (a) Per-image pixel stats: mean brightness (from cell 02), bright-spot fraction
#     (pixels > 200 on 0-255 gray), bright pixels upper-half vs lower-half,
#     p99 brightness, saturated-pixel count. Distributions compared across
#     real night (ExDark, ACDC) vs synth night vs day.
# (b) Within dark images, median split by bright-spot fraction: compare T+b-vs-raw
#     ECE in the low-glare half vs the high-glare half (FT YOLOv10m + YOLO11).
# Loads diag_matched_{ft,yolo11}.pkl from cell 02 (no re-matching) and the YOLO11
# pred pickles for image paths. ACDC images come from the attached public
# ACDC-Dataset; if they are NOT resolvable, ACDC is SKIPPED for pixel stats and
# the cell prints an explicit note (ExDark is then the real-night representative).
# Saves: diag_exp2_pixel_stats.csv, diag_exp2_glare_split.csv,
#   diag_exp2_glare_dist.png.
# Expected runtime: ~5-10 min (estimate; PIL reads of 13,453 images, no GPU).

import os, sys, glob, json, pickle, re, math, subprocess, time
import collections

T0 = time.time()
print("Sequel diagnosis cell 03 - EXP 2 glare confounders - starting")
WORK = "/kaggle/working"
INPUT = "/kaggle/input"
N_BINS = 15

def _ensure(import_name, pip_spec):
    try:
        __import__(import_name)
        print("have", import_name)
        return True
    except ImportError:
        print("installing", pip_spec, "...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_spec])
            __import__(import_name)
            print("installed", pip_spec)
            return True
        except Exception as e:
            print("WARNING: could not install", pip_spec, "->", e)
            return False

_ensure("numpy", "numpy>=2.1")
_ensure("PIL", "pillow")
_ensure("matplotlib", "matplotlib")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
print("numpy", np.__version__)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))

def clip_conf(p):
    return np.clip(p, 1e-6, 1 - 1e-6)

def ece(conf, label):
    conf = np.asarray(conf); label = np.asarray(label)
    if len(conf) == 0:
        return float("nan")
    bins = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    bc = np.bincount(bins, minlength=N_BINS).astype(np.float64)
    bt = np.bincount(bins, weights=label, minlength=N_BINS)
    bs = np.bincount(bins, weights=conf, minlength=N_BINS)
    nz = bc > 0
    acc = np.zeros(N_BINS); avg = np.zeros(N_BINS)
    acc[nz] = bt[nz] / bc[nz]
    avg[nz] = bs[nz] / bc[nz]
    return float(np.sum(np.abs(avg - acc) * bc) / bc.sum()) if bc.sum() > 0 else float("nan")

# ---- load matched records from cell 02 ----
def load_matched(det):
    path = os.path.join(WORK, f"diag_matched_{det}.pkl")
    if not os.path.exists(path):
        raise SystemExit(f"STOP: {path} not found - run cell 02 first")
    with open(path, "rb") as f:
        d = pickle.load(f)
    print(f"loaded diag_matched_{det}.pkl: sets {list(d['sets'].keys())}, "
          f"terc cuts {d['terc_cuts']}")
    return d

M_FT = load_matched("ft")
M_Y11 = load_matched("yolo11")

def make_apply(params):
    platt_a, platt_b = params["platt_a"], params["platt_b"]
    iso, TEMP_T, TB = params["iso"], params["temp_T"], params["tb"]
    BR_MEAN, BR_STD = params["br_mean"], params["br_std"]
    def apply_methods(conf, bright):
        z = (bright - BR_MEAN) / BR_STD
        out = {}
        out["raw"] = clip_conf(conf)
        out["platt-day"] = clip_conf(sigmoid(platt_a * logit(conf) + platt_b))
        out["isotonic-day"] = clip_conf(iso.predict(conf)) if iso is not None else clip_conf(conf)
        out["temperature"] = clip_conf(sigmoid(logit(conf) / TEMP_T))
        logt = TB[0] + TB[1] * z
        b = TB[2] + TB[3] * z
        out["T+b"] = clip_conf(sigmoid((logit(conf) + b) / np.exp(np.clip(logt, -3, 3))))
        return out
    return apply_methods

APPLY = {"ft": make_apply(M_FT["params"]), "yolo11": make_apply(M_Y11["params"])}

# ---- image paths: YOLO11 pred pickles (same 13,453 images for both detectors) ----
def load_pred_paths(fname, label):
    path = os.path.join(WORK, fname)
    if not os.path.exists(path):
        raise SystemExit("STOP: pred pickle not found (run cell 01 first): " + path)
    with open(path, "rb") as f:
        d = pickle.load(f)
    plist = d["preds"] if isinstance(d, dict) and "preds" in d else d
    print(f"loaded {label}: {len(plist)} images")
    return plist

PATHS = {
    "daystrict": load_pred_paths("yolo11_daystrict_preds.pkl", "YOLO11 day-strict"),
    "synth": load_pred_paths("yolo11_synth_preds.pkl", "YOLO11 synth"),
    "bdd10k": load_pred_paths("yolo11_10k_preds.pkl", "YOLO11 BDD 10k"),
    "acdc": load_pred_paths("yolo11_acdc_preds.pkl", "YOLO11 ACDC"),
    "exdark": load_pred_paths("yolo11_exdark_preds.pkl", "YOLO11 ExDark"),
}
for k, v in PATHS.items():
    exp = {"daystrict": 346, "synth": 976, "bdd10k": 4381, "acdc": 406, "exdark": 7344}[k]
    if len(v) != exp:
        raise SystemExit(f"STOP: {k} paths: {len(v)} images, expected {exp}")

def build_image_index():
    idx = {}
    for pat in ("**/*.jpg", "**/*.jpeg", "**/*.png"):
        for p in glob.glob(os.path.join(INPUT, pat), recursive=True):
            idx.setdefault(os.path.basename(p), p)
        for p in glob.glob(os.path.join(WORK, pat), recursive=True):
            idx.setdefault(os.path.basename(p), p)
    print("image index built:", len(idx), "unique basenames")
    return idx

IMG_INDEX = build_image_index()

def resolve_image_path(pred):
    p = pred.get("path") or ""
    if p and os.path.exists(p):
        return p
    base = os.path.basename(str(p)) or str(pred.get("fid") or "")
    if base in IMG_INDEX:
        return IMG_INDEX[base]
    return None

# ---- per-image pixel stats ----
def pixel_stats(gray):
    """gray: float64 0-255 array. Returns dict of glare stats."""
    h, w = gray.shape
    bright_frac = float((gray > 200).mean())
    upper = gray[:h // 2, :]
    lower = gray[h // 2:, :]
    n_up = int((upper > 200).sum())
    n_lo = int((lower > 200).sum())
    ratio = float(n_up / max(1, n_lo))
    p99 = float(np.percentile(gray, 99))
    n_sat = int((gray >= 250).sum())
    return {"bright_frac": bright_frac, "n_bright_upper": n_up, "n_bright_lower": n_lo,
            "bright_ratio_up_lo": ratio, "p99": p99, "n_sat": n_sat}

SET_LABELS = [("daystrict", "day-strict (day)"), ("synth", "synth night"),
              ("bdd10k", "BDD 10k Night+Rain"), ("acdc", "ACDC val"), ("exdark", "ExDark")]
stats = {}   # set key -> list of dicts aligned with PATHS[key] (None if image missing)
missing = {}
for key, label_name in SET_LABELS:
    rows = []
    miss = 0
    for p in PATHS[key]:
        path = resolve_image_path(p)
        if path is None:
            miss += 1
            rows.append(None)
            continue
        try:
            with Image.open(path) as im:
                g = np.asarray(im.convert("L"), dtype=np.float64)
            rows.append(pixel_stats(g))
        except Exception as e:
            print(f"WARNING: could not read {path}: {e}")
            miss += 1
            rows.append(None)
    stats[key] = rows
    missing[key] = miss
    n_ok = len(rows) - miss
    print(f"pixel stats {label_name}: {n_ok}/{len(rows)} images read, missing {miss}")

ACDC_OK = missing["acdc"] <= 40   # allow a few missing; >10% missing = not usable
if not ACDC_OK:
    print("\n*** NOTE: ACDC val images are NOT available in this session "
          f"({missing['acdc']}/406 missing). ***")
    print("*** Pixel stats and the glare split below use ExDark as the real-night ***")
    print("*** representative for ACDC. This is stated explicitly, not silently substituted. ***")

# ---- distributions table ----
STAT_NAMES = ["bright_frac", "bright_ratio_up_lo", "p99", "n_sat"]
print("\n=== Per-image pixel-stat distributions (mean / median / Q1 / Q3) ===")
print("set | stat | mean | median | Q1 | Q3 | min | max")
dist_rows = []
for key, label_name in SET_LABELS:
    if key == "acdc" and not ACDC_OK:
        print(f"{label_name}: SKIPPED (images not available - see note above)")
        continue
    vals = {s: np.array([r[s] for r in stats[key] if r is not None], dtype=np.float64)
            for s in STAT_NAMES}
    for s in STAT_NAMES:
        v = vals[s]
        print(f"{label_name:22s} | {s:18s} | {v.mean():.4f} | {np.median(v):.4f} | "
              f"{np.percentile(v, 25):.4f} | {np.percentile(v, 75):.4f} | {v.min():.4f} | {v.max():.4f}")
        dist_rows.append({"test_set": key, "stat": s, "mean": float(v.mean()),
                          "median": float(np.median(v)), "q1": float(np.percentile(v, 25)),
                          "q3": float(np.percentile(v, 75)), "min": float(v.min()),
                          "max": float(v.max()), "n_images": int(len(v))})

# ---- glare median split: ECE in low-glare vs high-glare halves (dark images only) ----
# Dark images = bottom tercile of mean brightness within the set (synth-train cuts
# from cell 02 are in the matched pickle). Split those dark images at the MEDIAN
# bright_frac of the dark images in that set, then ECE raw vs T+b in each half.
print("\n=== Glare median split WITHIN DARK images (dark = bottom synth tercile) ===")
print("If glare misleads the temperature, T+b should fail MORE in the high-glare half.")
import csv
split_rows = []
for det, M in [("ft", M_FT), ("yolo11", M_Y11)]:
    print(f"\n-- {det} --")
    for key, label_name in [("bdd10k", "BDD 10k Night+Rain"), ("acdc", "ACDC val"), ("exdark", "ExDark")]:
        if key == "acdc" and not ACDC_OK:
            print(f"  {label_name}: SKIPPED (ACDC images not available for bright_frac)")
            split_rows.append({"detector": det, "test_set": key, "half": "low-glare",
                               "n_images": "", "n_preds": "", "ece_raw": "", "ece_T+b": "",
                               "gap_T+b_minus_raw": "", "note": "ACDC images not available"})
            continue
        S = M["sets"][key]
        conf, y, br = S["conf"], S["label"], S["bright"]
        img_idx, ib = S["img_idx"], S["img_bright"]
        cal = APPLY[det](conf, br)
        terc_cuts = M["terc_cuts"]
        dark_img = ib <= terc_cuts[0]
        bf = np.array([stats[key][i]["bright_frac"] if stats[key][i] is not None else np.nan
                       for i in range(len(ib))], dtype=np.float64)
        dark_bf = bf[dark_img]
        med = float(np.nanmedian(dark_bf))
        print(f"  {label_name}: dark images {int(dark_img.sum())}, "
              f"median bright_frac among dark = {med:.4f}")
        for half, hmask_img in [("low-glare", dark_img & (bf <= med)),
                                ("high-glare", dark_img & (bf > med))]:
            n_img = int(hmask_img.sum())
            pmask = hmask_img[img_idx]
            n_pred = int(pmask.sum())
            e_raw = ece(cal["raw"][pmask], y[pmask]) if n_pred else float("nan")
            e_tb = ece(cal["T+b"][pmask], y[pmask]) if n_pred else float("nan")
            print(f"    {half:10s}: n_img={n_img:5d}, n_pred={n_pred:6d}, "
                  f"ECE raw={e_raw:.4f}, ECE T+b={e_tb:.4f}, gap T+b-raw={e_tb - e_raw:+.4f}")
            split_rows.append({"detector": det, "test_set": key, "half": half,
                               "n_images": n_img, "n_preds": n_pred,
                               "ece_raw": round(float(e_raw), 4), "ece_T+b": round(float(e_tb), 4),
                               "gap_T+b_minus_raw": round(float(e_tb - e_raw), 4), "note": ""})

# ---- save CSVs ----
with open(os.path.join(WORK, "diag_exp2_pixel_stats.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test_set", "image", "mean_bright", "bright_frac", "n_bright_upper",
                "n_bright_lower", "bright_ratio_up_lo", "p99", "n_sat"])
    for key, _label in SET_LABELS:
        for i, p in enumerate(PATHS[key]):
            r = stats[key][i]
            mb = M_FT["sets"][key]["img_bright"][i]
            if r is None:
                w.writerow([key, os.path.basename(str(p.get("path") or p.get("fid"))),
                            f"{mb:.2f}", "", "", "", "", "", ""])
            else:
                w.writerow([key, os.path.basename(str(p.get("path") or p.get("fid"))),
                            f"{mb:.2f}", f"{r['bright_frac']:.4f}", r["n_bright_upper"],
                            r["n_bright_lower"], f"{r['bright_ratio_up_lo']:.4f}",
                            f"{r['p99']:.1f}", r["n_sat"]])
print("saved csv:", os.path.join(WORK, "diag_exp2_pixel_stats.csv"))

with open(os.path.join(WORK, "diag_exp2_glare_split.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["detector", "test_set", "half", "n_images", "n_preds",
                                      "ece_raw", "ece_T+b", "gap_T+b_minus_raw", "note"])
    w.writeheader()
    for r in split_rows:
        w.writerow(r)
print("saved csv:", os.path.join(WORK, "diag_exp2_glare_split.csv"))

# ---- plots: distributions per stat per set ----
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Exp 2 - glare / bright-spot stats by test set", fontsize=13)
plot_sets = [("daystrict", "day"), ("synth", "synth"), ("bdd10k", "BDD 10k"),
             ("acdc", "ACDC"), ("exdark", "ExDark")]
for ax, stat in zip(axes.flat, STAT_NAMES):
    data = []
    labels = []
    for key, lab in plot_sets:
        if key == "acdc" and not ACDC_OK:
            continue
        v = np.array([r[stat] for r in stats[key] if r is not None], dtype=np.float64)
        data.append(v)
        labels.append(f"{lab} (n={len(v)})")
    ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_title(stat)
    ax.grid(True, alpha=0.3)
    if stat in ("bright_ratio_up_lo", "n_sat"):
        ax.set_yscale("log")
for ax in axes.flat:
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(20)
        lbl.set_fontsize(8)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out_png = os.path.join(WORK, "diag_exp2_glare_dist.png")
fig.savefig(out_png, dpi=150)
plt.close(fig)
print("saved plot:", out_png)

print(f"\nTotal time: {(time.time() - T0) / 60:.1f} min")
print("DONE cell-03-exp2-glare-confounders")
