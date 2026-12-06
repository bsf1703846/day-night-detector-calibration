# Step 3 - Faster R-CNN calibration cell (self-contained)
# Adaptation of the YOLO11 calibration cell (step3_calib_yolo11_cell.py): same
# loaders, matching, fitting, ECE/mAP/bootstrap and saving code, refit on
# Faster R-CNN's OWN predictions (COCO weights). It computes everything from the
# loaded preds + GT. Nothing is invented.
# Run ONLY this cell, one time. No prediction, no inference, no GPU needed.

import os, sys, glob, json, pickle, re, math, subprocess, time
import collections

T0 = time.time()
print("Step 3 - Faster R-CNN calibration - starting")

# ---- pip installs FIRST: only numpy / scikit-learn / scipy / pillow, if missing ----
# Never pin or reinstall ultralytics or torch here. No torch import in this cell.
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
_ensure("sklearn", "scikit-learn")
_ensure("scipy", "scipy")
_ensure("PIL", "pillow")

import numpy as np
from PIL import Image
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import roc_auc_score
    HAVE_SKLEARN = True
except Exception as e:
    HAVE_SKLEARN = False
    print("WARNING: sklearn not available:", e)
try:
    from scipy.optimize import minimize
    HAVE_SCIPY = True
except Exception as e:
    HAVE_SCIPY = False
    print("WARNING: scipy not available:", e)

print("numpy", np.__version__, "sklearn", HAVE_SKLEARN, "scipy", HAVE_SCIPY)

# ---- constants ----
BDD_NAMES = ["bicycle", "bus", "car", "motorcycle", "person", "rider",
             "traffic light", "traffic sign", "train", "truck"]
NAME2BDD = {n: i for i, n in enumerate(BDD_NAMES)}
KEEP_BDD = {0, 1, 2, 3, 4, 6, 9}          # 7-class keep set (BDD ids)
KEEP_EXDARK = {0, 1, 2, 3, 4}             # 5-class ExDark evaluation (BDD ids)
WORK = "/kaggle/working"
INPUT = "/kaggle/input"
N_BINS = 15
N_BOOT = 1000
BOOT_SEED = 1

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))

def clip_conf(p):
    return np.clip(p, 1e-6, 1 - 1e-6)

def norm_key(s):
    """Normalise a GT/pred key so basename matching works across datasets."""
    if s is None:
        return ""
    s = str(s).replace("\\", "/").split("/")[-1]          # basename
    if "." in s:
        s = s.rsplit(".", 1)[0]                            # strip extension
    s = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", s)              # ExDark .rf.<hash>
    s = re.sub(r"_leftImg8bit$", "", s)                    # ACDC suffix
    return s

def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    w = max(0.0, x2 - x1); h = max(0.0, y2 - y1)
    inter = w * h
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

# ---- load Faster R-CNN pred pickles ----
PRED_FILES = {
    "daystrict": "frcnn_daystrict_preds.pkl",
    "synth": "frcnn_synth_preds.pkl",
    "bdd10k": "frcnn_10k_preds.pkl",
    "acdc": "frcnn_acdc_preds.pkl",
    "exdark": "frcnn_exdark_preds.pkl",
}
preds = {}
for key, fname in PRED_FILES.items():
    path = os.path.join(WORK, fname)
    if not os.path.exists(path):
        raise SystemExit("STOP: pred pickle not found: " + path)
    with open(path, "rb") as f:
        d = pickle.load(f)
    plist = d["preds"] if isinstance(d, dict) and "preds" in d else d
    preds[key] = plist
    n_boxes = sum(len(p.get("xyxy", [])) for p in plist)
    print(f"loaded {key}: {len(plist)} images, {n_boxes} boxes, file {fname}")
print("pred pickle keys per image (sample):", {k: list(preds[k][0].keys()) for k in preds})

# ---- load GT pickles (ACDC, ExDark) ----
def find_input(pattern):
    return sorted(glob.glob(os.path.join(INPUT, pattern), recursive=True))

def load_gt_pickle(fname):
    hits = find_input("**/" + fname)
    if not hits:
        raise SystemExit("STOP: GT pickle not found under /kaggle/input: " + fname)
    print("GT pickle found:", hits[0])
    with open(hits[0], "rb") as f:
        d = pickle.load(f)
    gt = d["gt"] if isinstance(d, dict) and "gt" in d else d
    print(f"  {fname}: type {type(d)}, gt entries {len(gt)}")
    return gt

acdc_gt_raw = load_gt_pickle("acdc_gt_val.pkl")
exdark_gt_raw = load_gt_pickle("exdark_gt.pkl")

# ACDC class mapping: print distribution first, then decide.
acdc_cls = collections.Counter()
for v in acdc_gt_raw.values():
    for cls, _box in v:
        acdc_cls[int(cls)] += 1
print("ACDC GT class distribution (raw cls -> count):", dict(sorted(acdc_cls.items())))
CITY2BDD = {18: 0, 15: 1, 13: 2, 17: 3, 11: 4, 12: 5, 6: 6, 7: 7, 14: 9, 16: 8}
if set(acdc_cls) <= set(CITY2BDD):
    acdc_map = CITY2BDD
    print("ACDC mapping used: Cityscapes trainIds -> BDD ids", CITY2BDD)
elif set(acdc_cls) <= set(range(10)):
    acdc_map = {i: i for i in range(10)}
    print("ACDC mapping used: already BDD ids 0-9, used as-is")
else:
    raise SystemExit("STOP: ACDC GT classes are neither Cityscapes trainIds nor BDD ids: "
                     + str(sorted(acdc_cls)))

def map_gt(raw_gt, mapping, keep, label):
    """Map GT dict {key: [(cls, box), ...]} to {norm_key: [(bdd_cls, box), ...]}, filtered to keep."""
    out = {}
    dropped_boxes = 0
    total_boxes = 0
    for k, v in raw_gt.items():
        lst = []
        for cls, box in v:
            total_boxes += 1
            b = mapping.get(int(cls))
            if b is None or b not in keep:
                dropped_boxes += 1
                continue
            lst.append((int(b), [float(x) for x in box]))
        out[norm_key(k)] = lst
    print(f"{label}: {len(out)} images, {total_boxes} boxes, {dropped_boxes} dropped (unmapped / not in keep set)")
    return out

acdc_gt = map_gt(acdc_gt_raw, acdc_map, KEEP_BDD, "ACDC GT")

# ExDark class mapping - CORRECTED identity mapping (verified 5 Dec 2026 22:25 PKT):
# The GT pickle ALREADY stores BDD ids (the run cell that built exdark_gt.pkl
# applied EX2BDD={0:0, 3:1, 4:2, 9:3, 10:4} to the raw YOLO ids). Applying that
# data.yaml names-order mapping a second time was the double-mapping bug: it dropped
# BDD bus/car and relabelled motorcycle->bus, person->car, giving bus/car AP ~0.0000
# and mAP 0.2340 instead of the correct 0.7039. Do NOT apply it again.
# Correct mapping is identity: 0 bicycle, 1 bus, 2 car, 3 motorcycle, 4 person.
# data.yaml names order (for reference only, NOT applied here):
# ['Bicycle','Boat','Bottle','Bus','Car','Cat','Chair','Cup','Dog','Motorbike','People','Table']
EXDARK_NAMES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair",
                "Cup", "Dog", "Motorbike", "People", "Table"]
EXDARK2BDD = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
print("ExDark mapping used: GT pickle ids are ALREADY BDD ids, used as-is", EXDARK2BDD,
      "-> 5-class evaluation (bicycle, bus, car, motorcycle, person)")
exdark_cls = collections.Counter()
for v in exdark_gt_raw.values():
    for cls, _box in v:
        exdark_cls[int(cls)] += 1
print("ExDark GT class distribution (raw cls -> count):", dict(sorted(exdark_cls.items())))
if not set(exdark_cls) <= {0, 1, 2, 3, 4}:
    raise SystemExit("STOP: ExDark GT classes outside 0-4 (expected already-BDD ids): " + str(sorted(exdark_cls)))
exdark_gt = map_gt(exdark_gt_raw, EXDARK2BDD, KEEP_EXDARK, "ExDark GT")

# ---- load BDD GT (JSON first, YOLO txt fallback) ----
def load_bdd_gt():
    """Return (gt_dict, groups_dict) where groups_dict[norm_key] = 'day'/'night'/'rain' or None."""
    json_files = find_input("**/*.json")
    gt = {}
    groups = {}
    json_used = []
    for jf in json_files:
        try:
            with open(jf) as f:
                data = json.load(f)
        except Exception:
            continue
        if isinstance(data, dict):
            data = data.get("labels", data.get("images", []))
        if not isinstance(data, list) or not data:
            continue
        if not isinstance(data[0], dict) or "labels" not in data[0] or "name" not in data[0]:
            continue
        n = 0
        for item in data:
            lst = []
            for o in item.get("labels", []):
                cat = o.get("category")
                box = o.get("box2d")
                if cat not in NAME2BDD or not box:
                    continue
                b = NAME2BDD[cat]
                if b not in KEEP_BDD:
                    continue
                lst.append((b, [float(box["x1"]), float(box["y1"]),
                                float(box["x2"]), float(box["y2"])]))
            key = norm_key(item["name"])
            gt[key] = lst
            n += 1
            attrs = item.get("attributes", {}) or {}
            tod = str(attrs.get("timeofday", "")).lower()
            weather = str(attrs.get("weather", "")).lower()
            if "rain" in weather:
                groups[key] = "rain"
            elif "night" in tod:
                groups[key] = "night"
            else:
                groups[key] = "day"
        json_used.append((jf, n))
        print("BDD JSON GT file used:", jf, "images:", n)
    if gt:
        print("BDD GT loaded from JSON:", len(gt), "images; files:", json_used)
        return gt, groups
    # Fallback: YOLO txt labels (no timeofday/weather attributes -> groups unknown)
    txt_files = find_input("**/labels/**/*.txt")
    if not txt_files:
        txt_files = find_input("**/*.txt")
    txt_files = [t for t in txt_files if "classes" not in os.path.basename(t)]
    if not txt_files:
        raise SystemExit("STOP: BDD GT not found: no JSON labels and no YOLO txt labels under /kaggle/input")
    for tf in txt_files:
        key = norm_key(os.path.basename(tf))
        lst = []
        with open(tf) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                b = int(float(parts[0]))
                if b not in KEEP_BDD:
                    continue
                # cx cy w h normalised; convert to xyxy in pixels later (needs image size).
                # Store normalised here with a marker; converted in matching step.
                lst.append((b, [float(x) for x in parts[1:5]]))
        gt[key] = lst
    print("BDD GT loaded from YOLO txt (fallback):", len(gt), "images; groups unavailable (no attributes)")
    return gt, None

bdd_gt, bdd_groups = load_bdd_gt()
print("BDD GT images:", len(bdd_gt))
if bdd_groups:
    print("BDD GT group counts:", dict(collections.Counter(bdd_groups.values())))
    print("Group rule: weather=rain -> rain; else timeofday=night -> night; else day")

# ---- match preds to GT by basename/stem ----
def match_rate(pred_list, gt_dict, label):
    matched = 0
    for p in pred_list:
        key = norm_key(p.get("fid") or p.get("path"))
        if key in gt_dict:
            matched += 1
    print(f"{label}: GT matched {matched}/{len(pred_list)} images ({100.0 * matched / max(1, len(pred_list)):.1f}%)")
    if len(pred_list) > 0 and matched / len(pred_list) < 0.95:
        raise SystemExit(f"STOP: {label} GT match rate below 95% ({matched}/{len(pred_list)}) - check fid/GT keys")
    return matched

match_rate(preds["bdd10k"], bdd_gt, "BDD 10k")
match_rate(preds["daystrict"], bdd_gt, "day-strict train")
match_rate(preds["synth"], bdd_gt, "synth train (same GT as day-strict, by basename)")
match_rate(preds["acdc"], acdc_gt, "ACDC val")
match_rate(preds["exdark"], exdark_gt, "ExDark")

# ---- image index + per-image brightness (PIL), cached ----
# Reuse the YOLO11 brightness cache: same image files, keyed by resolved path.
# Load it if present, compute only missing entries, save back to the SAME path.
# Do NOT create a second cache file.
def build_image_index():
    idx = {}
    for pat in ("**/*.jpg", "**/*.jpeg", "**/*.png"):
        for p in glob.glob(os.path.join(INPUT, pat), recursive=True):
            idx.setdefault(os.path.basename(p), p)
        for p in glob.glob(os.path.join(WORK, pat), recursive=True):
            idx.setdefault(os.path.basename(p), p)
    print("image index built:", len(idx), "unique basenames from /kaggle/input + /kaggle/working")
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

BRIGHT_CACHE = os.path.join(WORK, "yolo11_brightness.pkl")
bright_cache = {}
if os.path.exists(BRIGHT_CACHE):
    with open(BRIGHT_CACHE, "rb") as f:
        bright_cache = pickle.load(f)
    print("brightness cache loaded (reused from YOLO11 run):", len(bright_cache), "entries from", BRIGHT_CACHE)
else:
    print("brightness cache not found, will compute and save to", BRIGHT_CACHE)

def get_brightness(pred):
    """Return (mean_gray, std_gray, w, h) for an image; uses cache, else PIL."""
    path = resolve_image_path(pred)
    if path is None:
        return None
    if path in bright_cache:
        return bright_cache[path]
    try:
        with Image.open(path) as im:
            w, h = im.size
            g = np.asarray(im.convert("L"), dtype=np.float64)
        bright_cache[path] = (float(g.mean()), float(g.std()), int(w), int(h))
        return bright_cache[path]
    except Exception as e:
        print("WARNING: could not read image", path, "->", e)
        return None

# Compute brightness for every image in every set; STOP if any image is missing.
brightness = {}   # set key -> list per image (mean, std, w, h), aligned with preds[key]
missing_total = 0
for key in ["daystrict", "synth", "bdd10k", "acdc", "exdark"]:
    arr = []
    missing = 0
    for p in preds[key]:
        b = get_brightness(p)
        if b is None:
            missing += 1
            arr.append((np.nan, np.nan, 0, 0))
        else:
            arr.append(b)
    brightness[key] = arr
    missing_total += missing
    print(f"brightness {key}: {len(arr)} images, missing {missing}")
if missing_total > 0:
    raise SystemExit(f"STOP: {missing_total} image files missing - brightness cannot be computed, "
                     "check image paths / datasets before calibration")
with open(BRIGHT_CACHE, "wb") as f:
    pickle.dump(bright_cache, f)
print("brightness cache saved:", len(bright_cache), "entries ->", BRIGHT_CACHE)

# ---- detection matching: greedy, IoU>=0.5, same class, sorted by conf desc ----
def match_set(pred_list, gt_dict, bright_list, is_yolo_txt=False):
    """Return per-image records and GT counts.
    records: list per image of dict {conf, label, cls, bright} for each pred (all preds, no conf cut).
    gt_counts: Counter of GT boxes per class (keep set only)."""
    records = []
    gt_counts = collections.Counter()
    n_tp = n_fp = n_gt = 0
    for p, (bmean, bstd, w, h) in zip(pred_list, bright_list):
        key = norm_key(p.get("fid") or p.get("path"))
        gt_list = gt_dict.get(key, [])
        # YOLO txt fallback stores normalised cx cy w h; convert with image size.
        gt_boxes = []
        for cls, box in gt_list:
            if is_yolo_txt and len(box) == 4 and w > 0:
                cx, cy, bw, bh = box
                gt_boxes.append((cls, [ (cx - bw / 2) * w, (cy - bh / 2) * h,
                                        (cx + bw / 2) * w, (cy + bh / 2) * h ]))
            else:
                gt_boxes.append((cls, box))
            gt_counts[cls] += 1
            n_gt += 1
        # preds for this image
        xyxy = p.get("xyxy", [])
        conf = p.get("conf", [])
        cls = p.get("cls", [])
        order = sorted(range(len(conf)), key=lambda i: -conf[i])
        used = [False] * len(gt_boxes)
        recs = []
        for i in order:
            c = int(cls[i]); cf = float(conf[i]); box = [float(x) for x in xyxy[i]]
            best_j, best_iou = -1, 0.5
            for j, (gcls, gbox) in enumerate(gt_boxes):
                if used[j] or gcls != c:
                    continue
                v = iou_xyxy(box, gbox)
                if v >= best_iou:
                    best_iou, best_j = v, j
            if best_j >= 0:
                used[best_j] = True
                recs.append({"conf": cf, "label": 1, "cls": c, "bright": float(bmean)})
                n_tp += 1
            else:
                recs.append({"conf": cf, "label": 0, "cls": c, "bright": float(bmean)})
                n_fp += 1
        records.append(recs)
    print(f"  matched: TP {n_tp}, FP {n_fp}, GT boxes {n_gt}")
    return records, gt_counts

is_txt = bdd_groups is None
print("Matching day-strict train ...")
rec_day, gt_day = match_set(preds["daystrict"], bdd_gt, brightness["daystrict"], is_yolo_txt=is_txt)
print("Matching synth train ...")
rec_synth, gt_synth = match_set(preds["synth"], bdd_gt, brightness["synth"], is_yolo_txt=is_txt)
print("Matching BDD 10k test ...")
rec_bdd, gt_bdd = match_set(preds["bdd10k"], bdd_gt, brightness["bdd10k"], is_yolo_txt=is_txt)
print("Matching ACDC val ...")
rec_acdc, gt_acdc = match_set(preds["acdc"], acdc_gt, brightness["acdc"])
print("Matching ExDark ...")
rec_exdark, gt_exdark = match_set(preds["exdark"], exdark_gt, brightness["exdark"])
print("GT counts per class (keep set): BDD10k", dict(sorted(gt_bdd.items())),
      "ACDC", dict(sorted(gt_acdc.items())), "ExDark", dict(sorted(gt_exdark.items())))

def flatten(records):
    conf = np.array([r["conf"] for rec in records for r in rec], dtype=np.float64)
    label = np.array([r["label"] for rec in records for r in rec], dtype=np.int64)
    bright = np.array([r["bright"] for rec in records for r in rec], dtype=np.float64)
    cls = np.array([r["cls"] for rec in records for r in rec], dtype=np.int64)
    img_idx = np.array([i for i, rec in enumerate(records) for _ in rec], dtype=np.int64)
    return conf, label, bright, cls, img_idx

conf_day, y_day, br_day, _, _ = flatten(rec_day)
conf_syn, y_syn, br_syn, _, _ = flatten(rec_synth)
print(f"train matched preds: day-strict {len(conf_day)} (TP {int(y_day.sum())}), "
      f"synth {len(conf_syn)} (TP {int(y_syn.sum())})")

# Brightness standardisation for T+b: use synth train mean/std (printed, reused for test sets).
BR_MEAN = float(np.mean(br_syn)) if len(br_syn) else 0.0
BR_STD = float(np.std(br_syn)) if len(br_syn) else 1.0
if BR_STD == 0:
    BR_STD = 1.0
print(f"T+b brightness standardisation: synth train mean {BR_MEAN:.4f}, std {BR_STD:.4f} "
      "(brightness is mean grayscale 0-255)")

# ---- fit calibrators on Faster R-CNN's own train data ----
if not HAVE_SCIPY:
    raise SystemExit("STOP: scipy is required for Temperature and T+b fitting and it is not available")

# Platt-day: logistic regression on logit(conf), fitted on day-strict.
platt_a, platt_b = 1.0, 0.0
if HAVE_SKLEARN:
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    lr.fit(logit(conf_day).reshape(-1, 1), y_day)
    platt_a = float(lr.coef_[0][0]); platt_b = float(lr.intercept_[0])
    print(f"Platt-day fitted (sklearn LogisticRegression C=1.0 on logit(conf), day-strict): "
          f"a={platt_a:.4f}, b={platt_b:.4f}")
else:
    def _nll_ab(ab):
        a, b = ab
        p = clip_conf(sigmoid(a * logit(conf_day) + b))
        return float(-np.sum(y_day * np.log(p) + (1 - y_day) * np.log(1 - p)))
    res = minimize(_nll_ab, [1.0, 0.0], method="Nelder-Mead")
    platt_a, platt_b = float(res.x[0]), float(res.x[1])
    print(f"Platt-day fitted (scipy fallback): a={platt_a:.4f}, b={platt_b:.4f}")

# Isotonic-day: fitted on day-strict conf.
iso = None
if HAVE_SKLEARN:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(conf_day, y_day)
    print("Isotonic-day fitted (sklearn IsotonicRegression on conf, day-strict)")
else:
    print("WARNING: sklearn missing, Isotonic-day unavailable - will use raw conf for that method")

# Temperature: single T on logit, fitted on synth, NLL + L2 penalty 1.0 * log(T)^2.
def _temp_nll(logt):
    t = math.exp(logt[0])
    p = clip_conf(sigmoid(logit(conf_syn) / t))
    nll = float(-np.sum(y_syn * np.log(p) + (1 - y_syn) * np.log(1 - p)))
    return nll + 1.0 * logt[0] ** 2

res_t = minimize(_temp_nll, [0.0], method="Nelder-Mead")
TEMP_T = float(math.exp(res_t.x[0]))
print(f"Temperature fitted (synth train, NLL + 1.0*log(T)^2): T={TEMP_T:.4f} (logT={res_t.x[0]:.4f})")

# T+b synth v2 L2: logT_i = a0 + a1*z_i, b_i = c0 + c1*z_i, z = standardised brightness.
# calibrated = sigmoid((logit(conf) + b_i) / T_i)
# Objective: sum NLL + 1.0*(a1^2 + c1^2) + 0.01*(a0^2 + c0^2). Two starts, keep the better.
z_syn = (br_syn - BR_MEAN) / BR_STD
def _tb_nll(params):
    a0, a1, c0, c1 = params
    logt = a0 + a1 * z_syn
    b = c0 + c1 * z_syn
    p = clip_conf(sigmoid((logit(conf_syn) + b) / np.exp(np.clip(logt, -3, 3))))
    nll = float(-np.sum(y_syn * np.log(p) + (1 - y_syn) * np.log(1 - p)))
    return nll + 1.0 * (a1 ** 2 + c1 ** 2) + 0.01 * (a0 ** 2 + c0 ** 2)

best = None
for start in ([0.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0]):
    r = minimize(_tb_nll, start, method="L-BFGS-B")
    if best is None or r.fun < best.fun:
        best = r
TB = [float(x) for x in best.x]
print(f"T+b fitted (synth train, sum NLL + 1.0*(a1^2+c1^2) + 0.01*(a0^2+c0^2)): "
      f"a0={TB[0]:.4f}, a1={TB[1]:.4f}, c0={TB[2]:.4f}, c1={TB[3]:.4f}")
print(f"  (logT_i = a0 + a1*z_i, b_i = c0 + c1*z_i, z_i = (brightness - {BR_MEAN:.2f}) / {BR_STD:.2f})")

def apply_methods(conf, bright):
    """Return dict method -> calibrated conf array."""
    z = (bright - BR_MEAN) / BR_STD
    out = {}
    out["raw"] = clip_conf(conf)
    out["platt-day"] = clip_conf(sigmoid(platt_a * logit(conf) + platt_b))
    if iso is not None:
        out["isotonic-day"] = clip_conf(iso.predict(conf))
    else:
        out["isotonic-day"] = clip_conf(conf)
    out["temperature"] = clip_conf(sigmoid(logit(conf) / TEMP_T))
    logt = TB[0] + TB[1] * z
    b = TB[2] + TB[3] * z
    out["T+b"] = clip_conf(sigmoid((logit(conf) + b) / np.exp(np.clip(logt, -3, 3))))
    return out

METHODS = ["raw", "platt-day", "isotonic-day", "temperature", "T+b"]

# ---- ECE (15 equal-width bins) and AUROC ----
def ece(conf, label, weights=None):
    conf = np.asarray(conf); label = np.asarray(label)
    if len(conf) == 0:
        return float("nan")
    bins = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    if weights is None:
        weights = np.ones_like(conf)
    w = np.asarray(weights, dtype=np.float64)
    total = w.sum()
    if total == 0:
        return float("nan")
    bc = np.bincount(bins, weights=w, minlength=N_BINS)
    bt = np.bincount(bins, weights=w * label, minlength=N_BINS)
    bs = np.bincount(bins, weights=w * conf, minlength=N_BINS)
    nz = bc > 0
    acc = np.zeros(N_BINS); avg = np.zeros(N_BINS)
    acc[nz] = bt[nz] / bc[nz]
    avg[nz] = bs[nz] / bc[nz]
    return float(np.sum(np.abs(avg - acc) * bc) / total)

def auroc(conf, label):
    if len(np.unique(label)) < 2:
        return float("nan")
    if HAVE_SKLEARN:
        try:
            return float(roc_auc_score(label, conf))
        except Exception:
            pass
    # Manual rank-based AUROC fallback.
    order = np.argsort(conf)
    ranks = np.empty(len(conf)); ranks[order] = np.arange(1, len(conf) + 1)
    n_pos = int(label.sum()); n_neg = len(label) - n_pos
    return float((ranks[label == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

# ---- mAP@50, 101-point interpolation, on RAW confidence ranking ----
def ap101(records, gt_counts, keep_classes):
    """Per-class AP at IoU 0.5 using 101 recall points. Returns {cls: AP}."""
    out = {}
    for c in sorted(keep_classes):
        n_gt = int(gt_counts.get(c, 0))
        if n_gt == 0:
            continue
        items = []
        for rec in records:
            for r in rec:
                if r["cls"] == c:
                    items.append((r["conf"], r["label"]))
        items.sort(key=lambda x: -x[0])
        tp = np.cumsum([x[1] for x in items])
        fp = np.cumsum([1 - x[1] for x in items])
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / n_gt
        # 101-point interpolation.
        ap = 0.0
        for t in np.linspace(0, 1, 101):
            mask = rec >= t
            ap += float(prec[mask].max()) if np.any(mask) else 0.0
        out[c] = ap / 101.0
    return out

# ---- evaluate each test set ----
TEST_SETS = [
    ("bdd10k", "BDD 10k Night+Rain", rec_bdd, gt_bdd, KEEP_BDD),
    ("acdc", "ACDC val", rec_acdc, gt_acdc, KEEP_BDD),
    ("exdark", "ExDark", rec_exdark, gt_exdark, KEEP_EXDARK),
]
results = {}   # set key -> {method: ECE, 'auroc_raw', 'auroc_T+b', 'mAP', 'per_class_AP', 'n_images', 'n_preds'}
for key, label_name, records, gt_counts, keep in TEST_SETS:
    conf, y, br, _cls, img_idx = flatten(records)
    cal = apply_methods(conf, br)
    entry = {"name": label_name, "n_images": len(records), "n_preds": len(conf),
             "n_tp": int(y.sum()), "n_gt": int(sum(gt_counts.values()))}
    print(f"\n=== {label_name}: {len(records)} images, {len(conf)} preds, "
          f"TP {int(y.sum())}, GT boxes {int(sum(gt_counts.values()))} ===")
    for m in METHODS:
        entry["ece_" + m] = ece(cal[m], y)
        print(f"  ECE {m:14s} = {entry['ece_' + m]:.4f}")
    entry["auroc_raw"] = auroc(cal["raw"], y)
    entry["auroc_T+b"] = auroc(cal["T+b"], y)
    print(f"  AUROC raw = {entry['auroc_raw']:.4f}, AUROC T+b = {entry['auroc_T+b']:.4f} "
          "(Platt/Isotonic/Temperature are globally monotone in conf, so their AUROC equals raw; "
          "T+b is per-image, so its AUROC can differ slightly)")
    ap = ap101(records, gt_counts, keep)
    entry["per_class_AP"] = {int(k): float(v) for k, v in ap.items()}
    entry["mAP"] = float(np.mean(list(ap.values()))) if ap else float("nan")
    print(f"  mAP@50 (101-point AP, raw-confidence ranking, pooled over keep classes) = {entry['mAP']:.4f}")
    print(f"  per-class AP@50: " + ", ".join(f"{BDD_NAMES[c]}={v:.4f}" for c, v in sorted(ap.items())))
    results[key] = entry

# Per-group mAP for BDD 10k (day / night / rain), pooled over keep classes.
if bdd_groups is not None:
    print("\n=== BDD 10k per-group mAP@50 (101-point, raw ranking) ===")
    group_maps = {}
    for gname in ["day", "night", "rain"]:
        idx = [i for i, p in enumerate(preds["bdd10k"])
               if bdd_groups.get(norm_key(p.get("fid") or p.get("path"))) == gname]
        if not idx:
            print(f"  {gname}: no images")
            continue
        sub_records = [rec_bdd[i] for i in idx]
        sub_gt = collections.Counter()
        for i in idx:
            key = norm_key(preds["bdd10k"][i].get("fid") or preds["bdd10k"][i].get("path"))
            for cls, _box in bdd_gt.get(key, []):
                sub_gt[cls] += 1
        ap_g = ap101(sub_records, sub_gt, KEEP_BDD)
        m = float(np.mean(list(ap_g.values()))) if ap_g else float("nan")
        group_maps[gname] = {"n_images": len(idx), "mAP": m,
                             "per_class_AP": {int(k): float(v) for k, v in ap_g.items()}}
        print(f"  {gname}: {len(idx)} images, mAP@50 = {m:.4f}")
    results["bdd10k"]["per_group_mAP"] = group_maps
else:
    print("\nBDD 10k per-group mAP skipped: groups unavailable (YOLO txt GT has no attributes)")
    results["bdd10k"]["per_group_mAP"] = {}

# ---- bootstrap: 1000 resamples over images, seed 1, paired ECE differences ----
print(f"\n=== Bootstrap: {N_BOOT} resamples over images, seed {BOOT_SEED}, paired ECE differences ===")
print("Verdict rule (numbers first): T+b is significantly better than a baseline only if the "
      "whole 95% CI of (baseline ECE - T+b ECE) is > 0.")
rng = np.random.default_rng(BOOT_SEED)
boot = {}
for key, label_name, records, _gt, _keep in TEST_SETS:
    conf, y, br, _cls, img_idx = flatten(records)
    cal = apply_methods(conf, br)
    n_img = len(records)
    # Precompute per-pred bin index per method for fast ECE via bincount.
    bin_idx = {m: np.minimum((cal[m] * N_BINS).astype(int), N_BINS - 1) for m in METHODS}
    diffs = {b: [] for b in ["raw", "platt-day", "isotonic-day"]}
    for it in range(N_BOOT):
        sample = rng.integers(0, n_img, size=n_img)
        counts = np.bincount(sample, minlength=n_img).astype(np.float64)
        w = counts[img_idx]
        eces = {}
        for m in METHODS:
            bc = np.bincount(bin_idx[m], weights=w, minlength=N_BINS)
            bt = np.bincount(bin_idx[m], weights=w * y, minlength=N_BINS)
            bs = np.bincount(bin_idx[m], weights=w * cal[m], minlength=N_BINS)
            tot = w.sum()
            nz = bc > 0
            acc = np.zeros(N_BINS); avg = np.zeros(N_BINS)
            acc[nz] = bt[nz] / bc[nz]; avg[nz] = bs[nz] / bc[nz]
            eces[m] = float(np.sum(np.abs(avg - acc) * bc) / tot) if tot > 0 else float("nan")
        for b in diffs:
            diffs[b].append(eces[b] - eces["T+b"])
    boot[key] = {}
    print(f"\n-- {label_name} (T+b ECE {results[key]['ece_T+b']:.4f}) --")
    for b in ["raw", "platt-day", "isotonic-day"]:
        arr = np.array(diffs[b])
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        mean = float(arr.mean())
        boot[key][b] = {"mean_diff": mean, "ci_lo": lo, "ci_hi": hi}
        print(f"  {b} ECE - T+b ECE: mean {mean:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}] "
              f"(baseline ECE {results[key]['ece_' + b]:.4f})")
        if lo > 0:
            print(f"  verdict: T+b significantly better than {b} (whole CI above zero)")
        elif hi < 0:
            print(f"  verdict: T+b significantly WORSE than {b} (whole CI below zero)")
        else:
            print(f"  verdict: no significant difference vs {b} (CI includes zero)")

# ---- save results ----
out_pkl = os.path.join(WORK, "frcnn_calib_results.pkl")
payload = {
    "platt": {"a": platt_a, "b": platt_b},
    "temperature_T": TEMP_T,
    "T+b": {"a0": TB[0], "a1": TB[1], "c0": TB[2], "c1": TB[3],
            "brightness_mean": BR_MEAN, "brightness_std": BR_STD},
    "results": results,
    "bootstrap": boot,
    "n_bins": N_BINS, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
    "methods": METHODS,
    "note": "Faster R-CNN (COCO weights); ExDark GT ids already BDD, identity mapping "
            "(double-mapping bug fixed). "
            "ECE 15 equal-width bins. mAP@50 101-point AP on raw-confidence ranking. "
            "T+b fitted on synth train; Platt/Isotonic fitted on day-strict train.",
}
with open(out_pkl, "wb") as f:
    pickle.dump(payload, f)
print("\nsaved results pickle:", out_pkl)

import csv
out_csv = os.path.join(WORK, "frcnn_calib_results.csv")
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test_set", "method", "ECE", "AUROC", "mAP@50"])
    for key, _label, _r, _g, _k in TEST_SETS:
        e = results[key]
        for m in METHODS:
            aur = ""
            if m == "raw":
                aur = f"{e['auroc_raw']:.4f}"
            elif m == "T+b":
                aur = f"{e['auroc_T+b']:.4f}"
            w.writerow([key, m, f"{e['ece_' + m]:.4f}", aur, f"{e['mAP']:.4f}"])
print("saved results csv:", out_csv)

print(f"\nTotal time: {(time.time() - T0) / 60:.1f} min")
print("DONE step3-calib-frcnn")
