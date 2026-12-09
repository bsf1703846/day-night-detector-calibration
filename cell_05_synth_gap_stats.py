# Sequel diagnosis cell 05 - EXP 4: what is synthetic night missing? (run FIFTH, one time)
# Question: which real-night property explains the gap - motion blur, sensor noise,
# or glare bloom? Per-image stats on real night (ExDark; ACDC if images available)
# vs synth night vs day:
#   - motion-blur proxy: Laplacian variance (high = sharp, low = blurry).
#   - sensor-noise proxy: std of (gray - GaussianBlur(gray, sigma 1.0)) [high-freq energy],
#     and std of the Laplacian over dark pixels (gray < 50).
#   - glare-bloom proxy: mean brightness in a ring around saturated pixels
#     (saturated = gray >= 250; ring = 5x5 dilation minus the saturated mask).
# Then, within real night, split images into terciles of EACH stat and compare
# T+b-vs-raw ECE in each tercile - the stat whose tercile tracks the T+b failure
# is the one that explains the gap.
# Loads diag_matched_{ft,yolo11}.pkl from cell 02 (no re-matching) and the YOLO11
# pred pickles for image paths. ACDC images: if NOT resolvable, ACDC is SKIPPED
# for pixel stats and the cell prints an explicit note (ExDark is then the
# real-night representative).
# Saves: diag_exp5_image_stats.csv, diag_exp5_stat_terciles.csv,
#   diag_exp5_gap_stats.png.
# Expected runtime: ~5-10 min (estimate; cv2 Laplacian/blur on 13,453 images, no GPU).

import os, sys, glob, json, pickle, re, math, subprocess, time
import collections

T0 = time.time()
print("Sequel diagnosis cell 05 - EXP 4 synth-gap stats - starting")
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
_ensure("cv2", "opencv-python-headless")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
try:
    import cv2
    HAVE_CV2 = True
except Exception as e:
    HAVE_CV2 = False
    print("WARNING: cv2 not available:", e)
print("numpy", np.__version__, "cv2", HAVE_CV2)
if not HAVE_CV2:
    raise SystemExit("STOP: cv2 (opencv) is required for Laplacian/blur stats and it is not available")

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

def load_matched(det):
    path = os.path.join(WORK, f"diag_matched_{det}.pkl")
    if not os.path.exists(path):
        raise SystemExit(f"STOP: {path} not found - run cell 02 first")
    with open(path, "rb") as f:
        d = pickle.load(f)
    print(f"loaded diag_matched_{det}.pkl")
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

# ---- per-image stats ----
def image_gap_stats(gray):
    """gray: uint8 0-255 array. Returns motion-blur, noise and bloom proxies."""
    g64 = gray.astype(np.float64)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var())                       # motion-blur proxy (low = blurry)
    blur = cv2.GaussianBlur(g64, (0, 0), 1.0)
    hf = g64 - blur
    hf_std = float(hf.std())                         # sensor-noise proxy (high-freq energy)
    dark = g64 < 50
    if int(dark.sum()) >= 100:
        lap_dark_std = float(lap[dark].std())        # noise in flat dark regions
    else:
        lap_dark_std = float("nan")
    sat = gray >= 250
    n_sat = int(sat.sum())
    if n_sat > 0:
        kernel = np.ones((5, 5), np.uint8)
        dil = cv2.dilate(sat.astype(np.uint8), kernel).astype(bool)
        ring = dil & (~sat)
        bloom = float(g64[ring].mean()) if int(ring.sum()) > 0 else float("nan")
    else:
        bloom = 0.0
    return {"lap_var": lap_var, "hf_std": hf_std, "lap_dark_std": lap_dark_std,
            "bloom_ring_mean": bloom, "n_sat": n_sat}

SET_LABELS = [("daystrict", "day-strict (day)"), ("synth", "synth night"),
              ("bdd10k", "BDD 10k Night+Rain"), ("acdc", "ACDC val"), ("exdark", "ExDark")]
stats = {}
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
                g = np.asarray(im.convert("L"))
            rows.append(image_gap_stats(g))
        except Exception as e:
            print(f"WARNING: could not read {path}: {e}")
            miss += 1
            rows.append(None)
    stats[key] = rows
    missing[key] = miss
    print(f"gap stats {label_name}: {len(rows) - miss}/{len(rows)} images read, missing {miss}")

ACDC_OK = missing["acdc"] <= 40
if not ACDC_OK:
    print("\n*** NOTE: ACDC val images are NOT available in this session "
          f"({missing['acdc']}/406 missing). ***")
    print("*** Pixel stats below use ExDark as the real-night representative for ACDC. ***")
    print("*** This is stated explicitly, not silently substituted. ***")

# ---- distributions table ----
STAT_NAMES = ["lap_var", "hf_std", "lap_dark_std", "bloom_ring_mean"]
print("\n=== Per-image gap-stat distributions (mean / median / Q1 / Q3) ===")
print("Higher lap_var = sharper (less blur). Higher hf_std / lap_dark_std = more noise.")
print("Higher bloom_ring_mean = more glare bloom around saturated pixels.")
for key, label_name in SET_LABELS:
    if key == "acdc" and not ACDC_OK:
        print(f"{label_name}: SKIPPED (images not available - see note above)")
        continue
    for s in STAT_NAMES:
        v = np.array([r[s] for r in stats[key] if r is not None and not np.isnan(r[s])],
                     dtype=np.float64)
        print(f"{label_name:22s} | {s:15s} | mean {v.mean():10.2f} | median {np.median(v):10.2f} | "
              f"Q1 {np.percentile(v, 25):10.2f} | Q3 {np.percentile(v, 75):10.2f} | n={len(v)}")

# ---- tercile split WITHIN real night: does the stat track the T+b failure? ----
print("\n=== Stat terciles WITHIN each set: ECE raw vs T+b per tercile ===")
print("The stat whose tercile tracks the T+b-vs-raw gap is the one explaining the failure.")
import csv
terc_rows = []
for det, M in [("ft", M_FT), ("yolo11", M_Y11)]:
    print(f"\n-- {det} --")
    for key, label_name in [("exdark", "ExDark"), ("acdc", "ACDC val"), ("synth", "synth night (control)")]:
        if key == "acdc" and not ACDC_OK:
            print(f"  {label_name}: SKIPPED (ACDC images not available)")
            continue
        S = M["sets"][key]
        conf, y, br = S["conf"], S["label"], S["bright"]
        img_idx = S["img_idx"]
        cal = APPLY[det](conf, br)
        for s in STAT_NAMES:
            v = np.array([stats[key][i][s] if stats[key][i] is not None else np.nan
                          for i in range(len(stats[key]))], dtype=np.float64)
            ok = ~np.isnan(v)
            if int(ok.sum()) < 30:
                print(f"  {label_name} {s}: too few valid images ({int(ok.sum())}), skipped")
                continue
            cuts = np.nanpercentile(v, [100.0 / 3.0, 200.0 / 3.0])
            tid = np.clip(np.digitize(v, cuts), 0, 2)
            print(f"  {label_name} | {s} (cuts {cuts[0]:.2f} / {cuts[1]:.2f}):")
            for ti, tname in enumerate(["low", "mid", "high"]):
                tmask_img = (tid == ti) & ok
                n_img = int(tmask_img.sum())
                pmask = tmask_img[img_idx]
                n_pred = int(pmask.sum())
                e_raw = ece(cal["raw"][pmask], y[pmask]) if n_pred else float("nan")
                e_tb = ece(cal["T+b"][pmask], y[pmask]) if n_pred else float("nan")
                print(f"    {tname:4s}: n_img={n_img:5d}, n_pred={n_pred:6d}, "
                      f"ECE raw={e_raw:.4f}, ECE T+b={e_tb:.4f}, gap T+b-raw={e_tb - e_raw:+.4f}")
                terc_rows.append({"detector": det, "test_set": key, "stat": s, "tercile": tname,
                                  "n_images": n_img, "n_preds": n_pred,
                                  "ece_raw": round(float(e_raw), 4), "ece_T+b": round(float(e_tb), 4),
                                  "gap_T+b_minus_raw": round(float(e_tb - e_raw), 4)})

# ---- save CSVs ----
with open(os.path.join(WORK, "diag_exp5_image_stats.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test_set", "image", "mean_bright", "lap_var", "hf_std", "lap_dark_std",
                "bloom_ring_mean", "n_sat"])
    for key, _label in SET_LABELS:
        for i, p in enumerate(PATHS[key]):
            r = stats[key][i]
            mb = M_FT["sets"][key]["img_bright"][i]
            if r is None:
                w.writerow([key, os.path.basename(str(p.get("path") or p.get("fid"))),
                            f"{mb:.2f}", "", "", "", "", ""])
            else:
                w.writerow([key, os.path.basename(str(p.get("path") or p.get("fid"))),
                            f"{mb:.2f}", f"{r['lap_var']:.2f}", f"{r['hf_std']:.4f}",
                            (f"{r['lap_dark_std']:.2f}" if not np.isnan(r["lap_dark_std"]) else ""),
                            (f"{r['bloom_ring_mean']:.2f}" if not np.isnan(r["bloom_ring_mean"]) else ""),
                            r["n_sat"]])
print("saved csv:", os.path.join(WORK, "diag_exp5_image_stats.csv"))

with open(os.path.join(WORK, "diag_exp5_stat_terciles.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["detector", "test_set", "stat", "tercile", "n_images",
                                      "n_preds", "ece_raw", "ece_T+b", "gap_T+b_minus_raw"])
    w.writeheader()
    for r in terc_rows:
        w.writerow(r)
print("saved csv:", os.path.join(WORK, "diag_exp5_stat_terciles.csv"))

# ---- plots: distributions (log scale) + tercile ECE gaps ----
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Exp 4 - synth-gap stats by test set (log scale)", fontsize=13)
plot_sets = [("daystrict", "day"), ("synth", "synth"), ("bdd10k", "BDD 10k"),
             ("acdc", "ACDC"), ("exdark", "ExDark")]
for ax, stat in zip(axes.flat, STAT_NAMES):
    data, labels = [], []
    for key, lab in plot_sets:
        if key == "acdc" and not ACDC_OK:
            continue
        v = np.array([r[stat] for r in stats[key]
                      if r is not None and not np.isnan(r[stat]) and r[stat] > 0],
                     dtype=np.float64)
        data.append(v)
        labels.append(f"{lab} (n={len(v)})")
    ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_title(stat)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(20)
        lbl.set_fontsize(8)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out_png = os.path.join(WORK, "diag_exp5_gap_stats.png")
fig.savefig(out_png, dpi=150)
plt.close(fig)
print("saved plot:", out_png)

print(f"\nTotal time: {(time.time() - T0) / 60:.1f} min")
print("DONE cell-05-exp4-synth-gap-stats")
