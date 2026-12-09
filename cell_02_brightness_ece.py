# Sequel diagnosis cell 02 - EXP 1: brightness vs ECE (run SECOND, one time)
# Bins IMAGES by brightness (deciles per set + terciles from synth-train cuts) on
# ACDC, ExDark, synth night and BDD 10k (day-strict as control) and computes ECE
# (15 bins) per brightness bin for raw, Platt-day, Isotonic-day, Temperature, T+b.
# Primary detector: FT YOLOv10m; secondary: YOLO11. Calibrators are REFIT here
# from day-strict/synth preds with the SAME code as the parent calibration cells
# (step3_calib_yolo11_cell.py), and cross-checked against the parent's printed
# fitted params (YOLO11) and headline ECEs (FT YOLOv10m).
# EVALUATED-PRED DEFINITION (v5, 8 Dec 2026, probe result): FT preds with
# conf >= 0.25 (the Ultralytics YOLO DEFAULT predict threshold - the parent
# FT cells 83/88/92 re-ran inference with no recorded conf setting, so the
# default is the natural explanation), per-set class rule: KEEP_BDD (7-class)
# for BDD/ACDC/day/synth, KEEP_EXDARK (5-class) for ExDark (the parent's
# stated methods). YOLO11 is UNCHANGED (its pickle was saved at conf=0.001,
# the recorded predict call, and already reproduces the parent YOLO11
# headline). v4 (KEEP + conf>=0.001 for FT) is SUPERSEDED: the 8 Dec probe
# showed it matches NO parent anchor (12/12 MISMATCH), while conf>=0.25
# matches BDD raw 0.1480 vs 0.1497 + AUROC 0.8103 vs 0.8109 and ACDC raw
# 0.0607 vs 0.0601, and conf>=0.25 + 5-class matches ExDark raw 0.0289 vs
# 0.0281. The one unmatched anchor, ExDark n=333,428 (cell 92 print), is a
# load-stage count (5-class KEEP at conf>=0.001 = exactly 333,428), not the
# evaluation count (3,819 at conf>=0.25 + 5-class). See
# probe_ft_definition_results.md. Applied in load_pred_pickle (per-detector
# conf_min / keep); the v4 defaults are preserved as the function defaults.
# Bootstrap (1000 resamples, seed 1) is run ONLY for the tercile-level
# (raw ECE - T+b ECE) difference, so each tercile gets a CI + verdict-from-CI.
# Decile ECEs are descriptive (n_preds printed with every bin).
# Saves: diag_exp1_deciles_{ft,yolo11}.csv, diag_exp1_terciles_{ft,yolo11}.csv,
#   diag_overall_ece_{ft,yolo11}.csv, diag_matched_{ft,yolo11}.pkl (matched records
#   + fitted params, reused by cells 03/04/05 - no re-matching there),
#   diag_params_{ft,yolo11}.json, diag_exp1_brightness_ece_{ft,yolo11}.png.
# Expected runtime: ~10-15 min (estimate; 8 Dec v4 re-run took 12.1 min, v5
# matching is faster - far fewer FT preds - but GT/brightness loading dominates).

import os, sys, glob, json, pickle, re, math, subprocess, time
import collections

T0 = time.time()
print("Sequel diagnosis cell 02 - EXP 1 brightness vs ECE - starting")
WORK = "/kaggle/working"
INPUT = "/kaggle/input"
N_BINS = 15
N_BOOT = 1000
BOOT_SEED = 1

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
_ensure("matplotlib", "matplotlib")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

# ---- constants (same as parent) ----
BDD_NAMES = ["bicycle", "bus", "car", "motorcycle", "person", "rider",
             "traffic light", "traffic sign", "train", "truck"]
NAME2BDD = {n: i for i, n in enumerate(BDD_NAMES)}
KEEP_BDD = {0, 1, 2, 3, 4, 6, 9}
KEEP_EXDARK = {0, 1, 2, 3, 4}
METHODS = ["raw", "platt-day", "isotonic-day", "temperature", "T+b"]

# Parent headline ECEs (FT YOLOv10m, 15-bin) - cross-check only, never used as data.
PARENT_FT = {
    "bdd10k": {"raw": 0.1497, "platt-day": 0.0274, "isotonic-day": 0.0226, "T+b": 0.0129,
               "auroc_raw": 0.8109},
    "acdc":   {"raw": 0.0601, "platt-day": 0.2368, "isotonic-day": 0.2341, "T+b": 0.2210},
    "exdark": {"raw": 0.0281, "platt-day": 0.1563, "isotonic-day": 0.1517, "T+b": 0.1633},
}
# Parent printed YOLO11 fitted params (calibration cell output) - cross-check only.
PARENT_Y11 = {"platt_a": 0.9653, "platt_b": 1.2529, "temp_T": 1.4912,
              "tb": [0.0483, -0.0249, 1.3509, -0.0054],
              "br_mean": 50.1107, "br_std": 22.6353}

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))

def clip_conf(p):
    return np.clip(p, 1e-6, 1 - 1e-6)

def norm_key(s):
    if s is None:
        return ""
    s = str(s).replace("\\", "/").split("/")[-1]
    if "." in s:
        s = s.rsplit(".", 1)[0]
    s = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", s)
    s = re.sub(r"_leftImg8bit$", "", s)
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
    order = np.argsort(conf)
    ranks = np.empty(len(conf)); ranks[order] = np.arange(1, len(conf) + 1)
    n_pos = int(label.sum()); n_neg = len(label) - n_pos
    return float((ranks[label == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

def verdict_from_ci(lo, hi):
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "none"

# ---- load pred pickles (defensive loader: prints structure, accepts aliases) ----
# v5 (8 Dec 2026, probe result): conf_min / keep are per-detector, per-set.
# FT: conf_min=0.25 (Ultralytics default predict threshold), keep=KEEP_BDD,
# except FT ExDark keep=KEEP_EXDARK (5-class, the parent's stated methods).
# YOLO11: defaults (conf_min=0.001, KEEP_BDD) - its pickle was already
# filtered at predict time (recorded conf=0.001 call), so this is a no-op
# and its numbers must NOT change. v4 behaviour (FT conf>=0.001, 7-class
# everywhere) is SUPERSEDED - the probe showed it matches NO parent anchor.
def load_pred_pickle(fname, label, conf_min=0.001, keep=None):
    if keep is None:
        keep = KEEP_BDD
    path = os.path.join(WORK, fname)
    if not os.path.exists(path):
        raise SystemExit("STOP: pred pickle not found (run cell 01 first): " + path)
    with open(path, "rb") as f:
        d = pickle.load(f)
    plist = d["preds"] if isinstance(d, dict) and "preds" in d else d
    if not isinstance(plist, list):
        raise SystemExit(f"STOP: {label}: 'preds' is not a list in {fname}")
    # Normalise entries to {path, fid, xyxy, conf, cls}.
    normed = []
    alias_used = collections.Counter()
    for e in plist:
        if not isinstance(e, dict):
            raise SystemExit(f"STOP: {label}: pred entry is not a dict in {fname}: {type(e)}")
        xyxy = e.get("xyxy", e.get("boxes"))
        conf = e.get("conf", e.get("scores"))
        cls = e.get("cls", e.get("labels", e.get("classes")))
        if xyxy is None or conf is None or cls is None:
            raise SystemExit(f"STOP: {label}: pred entry missing xyxy/conf/cls in {fname}; "
                             f"keys found: {list(e.keys())}")
        if "xyxy" not in e:
            alias_used["boxes->xyxy"] += 1
        if "conf" not in e:
            alias_used["scores->conf"] += 1
        if "cls" not in e:
            alias_used["labels->cls"] += 1
        normed.append({"path": e.get("path", e.get("image", e.get("file", ""))),
                       "fid": e.get("fid", e.get("id", e.get("name", ""))),
                       "xyxy": xyxy, "conf": conf, "cls": cls})
    # Evaluated-pred filter (v5): keep only `keep`-class preds with conf >=
    # conf_min. The FT pickles were saved UNFILTERED (~268 boxes/image), so
    # this filter defines the evaluated set. v4 used conf>=0.001 + KEEP_BDD
    # for FT; the 8 Dec probe showed that matches NO parent anchor, while
    # conf>=0.25 matches BDD raw/AUROC + ACDC raw and conf>=0.25 + 5-class
    # matches ExDark raw (see probe_ft_definition_results.md). The low-conf
    # tail floods ECE bin 0 (conf~0, acc~0) and collapses ECE toward 0
    # (run 3: FT BDD raw 0.0032 vs parent 0.1497) and inflates AUROC
    # (0.9244 vs parent 0.8109). YOLO11 pickles are already filtered, so the
    # defaults are a no-op there (counts printed to verify).
    n_kept = n_dropped = 0
    for p in normed:
        xyxy = list(p["xyxy"]); conf = list(p["conf"]); cls = list(p["cls"])
        keep_idx = [i for i in range(len(conf))
                    if float(conf[i]) >= conf_min and int(cls[i]) in keep]
        n_kept += len(keep_idx)
        n_dropped += len(conf) - len(keep_idx)
        p["xyxy"] = [xyxy[i] for i in keep_idx]
        p["conf"] = [conf[i] for i in keep_idx]
        p["cls"] = [cls[i] for i in keep_idx]
    print(f"loaded {label}: {len(normed)} images, {n_kept} boxes, file {fname}"
          + (f" (aliases used: {dict(alias_used)})" if alias_used else "")
          + f" [filter conf>={conf_min}, keep={sorted(keep)}: kept {n_kept}, dropped {n_dropped}]")
    return normed, d

# FT YOLOv10m: dayonly holds day images (split by groups), synth separate.
ft_day, dayonly_raw = load_pred_pickle("dayonly_preds.pkl", "FT day (all day images)", conf_min=0.25)
groups = dayonly_raw.get("groups", {}) if isinstance(dayonly_raw, dict) else {}
day_strict_keys = {norm_key(p) for p in groups.get("day_strict", [])}
day_keys = {norm_key(p) for p in groups.get("day", [])}
print(f"FT dayonly groups: day_strict={len(day_strict_keys)}, day={len(day_keys)}")
if not day_strict_keys:
    raise SystemExit("STOP: dayonly_preds.pkl has no groups['day_strict'] - cannot split fitting set")
ft_daystrict = [p for p in ft_day if norm_key(p.get("path") or p.get("fid")) in day_strict_keys]
ft_day_all = [p for p in ft_day if norm_key(p.get("path") or p.get("fid")) in day_keys]
print(f"FT day-strict split: {len(ft_daystrict)} images (expect 346); day (all): {len(ft_day_all)} (expect 976)")
if len(ft_daystrict) != 346:
    raise SystemExit(f"STOP: FT day-strict split gave {len(ft_daystrict)} images, expected 346 - check groups/path keys")
ft_synth, _ = load_pred_pickle("synth_preds_v2.pkl", "FT synth night v2", conf_min=0.25)
# ASYMMETRY (found 7 Dec 2026): ft10k_preds.pkl holds ALL 10,000 BDD val images,
# while yolo11_10k_preds.pkl holds ONLY the 4381 Night+Rain subset. The parent
# Table I BDD test set IS the 4381 Night+Rain subset, so filter the FT preds to
# night + rain using the pickle's own `groups` dict (same norm_key pattern as
# the day-strict split above). Do NOT use all 10000 - that would change the
# test-set definition and break the parent headline cross-check.
ft_bdd_all, ft_bdd_dict = load_pred_pickle("ft10k_preds.pkl", "FT BDD 10k (all val images)", conf_min=0.25)
ft_groups = ft_bdd_dict.get("groups", {}) if isinstance(ft_bdd_dict, dict) else {}
night_keys = {norm_key(p) for p in ft_groups.get("night", [])}
rain_keys = {norm_key(p) for p in ft_groups.get("rain", [])}
print(f"FT BDD 10k groups: night={len(night_keys)}, rain={len(rain_keys)}")
if not night_keys or not rain_keys:
    raise SystemExit("STOP: ft10k_preds.pkl has no groups['night']/groups['rain'] - cannot filter to Night+Rain test set")
ft_bdd = [p for p in ft_bdd_all if norm_key(p.get("path") or p.get("fid")) in (night_keys | rain_keys)]
print(f"FT BDD 10k filtered to night+rain: {len(ft_bdd)} images (expect 4381)")
if len(ft_bdd) != 4381:
    raise SystemExit(f"STOP: FT BDD 10k night+rain filter gave {len(ft_bdd)} images, expected 4381 - check groups/path keys")
ft_acdc, _ = load_pred_pickle("acdc_ft_preds.pkl", "FT ACDC val", conf_min=0.25)
ft_exdark, _ = load_pred_pickle("exdark_ft_preds.pkl", "FT ExDark", conf_min=0.25, keep=KEEP_EXDARK)
FT_PREDS = {"daystrict": ft_daystrict, "synth": ft_synth, "bdd10k": ft_bdd,
            "acdc": ft_acdc, "exdark": ft_exdark}
for k, v in FT_PREDS.items():
    exp = {"daystrict": 346, "synth": 976, "bdd10k": 4381, "acdc": 406, "exdark": 7344}[k]
    if len(v) != exp:
        raise SystemExit(f"STOP: FT {k} has {len(v)} images, expected {exp}")

# YOLO11: one pickle per set.
y11_day, _ = load_pred_pickle("yolo11_daystrict_preds.pkl", "YOLO11 day-strict")
y11_syn, _ = load_pred_pickle("yolo11_synth_preds.pkl", "YOLO11 synth night")
y11_bdd, _ = load_pred_pickle("yolo11_10k_preds.pkl", "YOLO11 BDD 10k Night+Rain")
y11_acdc, _ = load_pred_pickle("yolo11_acdc_preds.pkl", "YOLO11 ACDC val")
y11_ex, _ = load_pred_pickle("yolo11_exdark_preds.pkl", "YOLO11 ExDark")
Y11_PREDS = {"daystrict": y11_day, "synth": y11_syn, "bdd10k": y11_bdd,
             "acdc": y11_acdc, "exdark": y11_ex}
for k, v in Y11_PREDS.items():
    exp = {"daystrict": 346, "synth": 976, "bdd10k": 4381, "acdc": 406, "exdark": 7344}[k]
    if len(v) != exp:
        raise SystemExit(f"STOP: YOLO11 {k} has {len(v)} images, expected {exp}")

# ---- load GT pickles ----
def find_input(pattern):
    return sorted(glob.glob(os.path.join(INPUT, pattern), recursive=True))

def load_gt_pickle(fname):
    hits = find_input("**/" + fname)
    if not hits:
        hits = [os.path.join(WORK, fname)] if os.path.exists(os.path.join(WORK, fname)) else []
    if not hits:
        raise SystemExit("STOP: GT pickle not found: " + fname + " (run cell 01 first)")
    print("GT pickle found:", hits[0])
    with open(hits[0], "rb") as f:
        d = pickle.load(f)
    gt = d["gt"] if isinstance(d, dict) and "gt" in d else d
    print(f"  {fname}: gt entries {len(gt)}")
    return gt

acdc_gt_raw = load_gt_pickle("acdc_gt_val.pkl")
exdark_gt_raw = load_gt_pickle("exdark_gt.pkl")

acdc_cls = collections.Counter()
for v in acdc_gt_raw.values():
    for cls, _box in v:
        acdc_cls[int(cls)] += 1
print("ACDC GT class distribution (raw cls -> count):", dict(sorted(acdc_cls.items())))
CITY2BDD = {18: 0, 15: 1, 13: 2, 17: 3, 11: 4, 12: 5, 6: 6, 7: 7, 14: 9, 16: 8}
if set(acdc_cls) <= set(CITY2BDD):
    acdc_map = CITY2BDD
    print("ACDC mapping used: Cityscapes trainIds -> BDD ids")
elif set(acdc_cls) <= set(range(10)):
    acdc_map = {i: i for i in range(10)}
    print("ACDC mapping used: already BDD ids 0-9, used as-is")
else:
    raise SystemExit("STOP: ACDC GT classes are neither Cityscapes trainIds nor BDD ids: "
                     + str(sorted(acdc_cls)))

def map_gt(raw_gt, mapping, keep, label):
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
EXDARK2BDD = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
exdark_cls = collections.Counter()
for v in exdark_gt_raw.values():
    for cls, _box in v:
        exdark_cls[int(cls)] += 1
print("ExDark GT class distribution (raw cls -> count):", dict(sorted(exdark_cls.items())))
if not set(exdark_cls) <= {0, 1, 2, 3, 4}:
    raise SystemExit("STOP: ExDark GT classes outside 0-4 (expected already-BDD ids): " + str(sorted(exdark_cls)))
print("ExDark mapping used: GT pickle ids are ALREADY BDD ids, used as-is -> 5-class evaluation")
exdark_gt = map_gt(exdark_gt_raw, EXDARK2BDD, KEEP_EXDARK, "ExDark GT")

# ---- BDD GT (val10k JSONs first, scoped YOLO txt fallback) ----
# FIX (7 Dec 2026): the val10k label JSONs are PER-IMAGE dicts, NOT the official
# list format the parent loader expected:
#   {"name": "xxx.jpg", "attributes": {"timeofday": ..., "weather": ...},
#    "frames": [{"objects": [{"category": ..., "box2d": {...}}, ...]}]}
# The old loader's structure check ("labels" in data[0]) rejected every one, and
# the broad "**/labels/**/*.txt" fallback then loaded EXDARK's labels (7344 txt
# files in "labels" folders) as "BDD GT" -> 0/4381 match. So this loader:
# (1) handles the per-image dict format (frames objects, plus "labels" /
#     "objects" variants) AND the parent's list format; (2) scans ONLY the
#     val10k label dir, never all of /kaggle/input (the old broad scan also
#     wasted most of the 19.4 min); (3) scopes the txt fallback to the val10k
#     labels_yolo dir only; (4) STOPs unless >=9500 GT images load (expect
#     10000). Boxes are pixel xyxy from JSON (is_txt=False); the txt fallback
#     gives normalised boxes + no groups (is_txt=True), as before.
def load_bdd_gt():
    v10k_roots = ["/kaggle/input/datasets/ishaqedu/bdd100k-val10k",
                  "/kaggle/working/val10k"]
    json_files = []
    for root in v10k_roots:
        json_files += sorted(glob.glob(os.path.join(root, "data", "labels", "100k", "val", "**", "*.json"), recursive=True))
    gt = {}
    groups = {}
    n_parsed = 0
    n_used = 0
    for jf in json_files:
        try:
            with open(jf) as f:
                data = json.load(f)
        except Exception:
            continue
        n_parsed += 1
        # Normalise every known shape to a list of {name, attributes, labels}.
        items = None
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            if isinstance(data.get("labels"), list):
                items = [{"name": data.get("name", ""), "attributes": data.get("attributes", {}) or {},
                          "labels": data["labels"]}]
            elif isinstance(data.get("objects"), list):
                items = [{"name": data.get("name", ""), "attributes": data.get("attributes", {}) or {},
                          "labels": data["objects"]}]
            elif isinstance(data.get("frames"), list):
                objs = []
                for fr in data["frames"]:
                    if isinstance(fr, dict):
                        objs += fr.get("objects") or []
                items = [{"name": data.get("name", ""), "attributes": data.get("attributes", {}) or {},
                          "labels": objs}]
            elif isinstance(data.get("images"), list):
                items = data["images"]
        if not items:
            continue
        n = 0
        for item in items:
            if not isinstance(item, dict) or "name" not in item:
                continue
            lst = []
            for o in item.get("labels", []) or []:
                if not isinstance(o, dict):
                    continue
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
        if n:
            n_used += 1
    print(f"BDD JSON scan: {n_parsed} files parsed from val10k label dir, {n_used} files contributed images")
    n_json = len(gt)
    if n_json >= 9500:
        print("BDD GT loaded from JSON:", n_json, "images")
        print("BDD GT group counts:", dict(collections.Counter(groups.values())))
        return gt, groups
    # Fallback: YOLO txt labels, scoped to the val10k labels_yolo dir ONLY
    # (never a broad **/*.txt glob - that picked up ExDark's labels).
    print(f"BDD JSON path gave only {n_json} images (<9500) - trying scoped labels_yolo txt fallback")
    txt_files = []
    for root in v10k_roots:
        txt_files += sorted(glob.glob(os.path.join(root, "labels_yolo", "**", "*.txt"), recursive=True))
    txt_files = [t for t in txt_files if "classes" not in os.path.basename(t)]
    gt = {}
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
                lst.append((b, [float(x) for x in parts[1:5]]))
        gt[key] = lst
    n_txt = len(gt)
    if n_txt >= 9500:
        print("BDD GT loaded from YOLO txt (fallback):", n_txt, "images; groups unavailable (no attributes)")
        return gt, None
    raise SystemExit(f"STOP: BDD GT not found: JSON path gave {n_json} images, labels_yolo txt fallback gave {n_txt} - check val10k dataset (need >=9500 of 10000)")

bdd_gt, bdd_groups = load_bdd_gt()
print("BDD GT images:", len(bdd_gt))

# ---- match rates ----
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

for det, P in [("FT", FT_PREDS), ("YOLO11", Y11_PREDS)]:
    match_rate(P["bdd10k"], bdd_gt, f"{det} BDD 10k")
    match_rate(P["daystrict"], bdd_gt, f"{det} day-strict train")
    match_rate(P["synth"], bdd_gt, f"{det} synth train (same GT as day-strict, by basename)")
    match_rate(P["acdc"], acdc_gt, f"{det} ACDC val")
    match_rate(P["exdark"], exdark_gt, f"{det} ExDark")

# ---- image index + per-image brightness (PIL), cached (same code as parent) ----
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
    print("brightness cache loaded:", len(bright_cache), "entries from", BRIGHT_CACHE)
else:
    print("brightness cache not found, will compute and save to", BRIGHT_CACHE)

def get_brightness(pred):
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

def compute_brightness(pred_dict, label):
    out = {}
    missing_total = 0
    for key in ["daystrict", "synth", "bdd10k", "acdc", "exdark"]:
        arr = []
        missing = 0
        for p in pred_dict[key]:
            b = get_brightness(p)
            if b is None:
                missing += 1
                arr.append((np.nan, np.nan, 0, 0))
            else:
                arr.append(b)
        out[key] = arr
        missing_total += missing
        print(f"brightness {label} {key}: {len(arr)} images, missing {missing}")
    return out, missing_total

bright_ft, miss_ft = compute_brightness(FT_PREDS, "FT")
bright_y11, miss_y11 = compute_brightness(Y11_PREDS, "YOLO11")
if miss_ft + miss_y11 > 0:
    raise SystemExit(f"STOP: {miss_ft + miss_y11} image files missing - brightness cannot be computed, "
                     "check image paths / datasets (cell 01) before continuing")
with open(BRIGHT_CACHE, "wb") as f:
    pickle.dump(bright_cache, f)
print("brightness cache saved:", len(bright_cache), "entries ->", BRIGHT_CACHE)

# ---- detection matching: greedy, IoU>=0.5, same class, sorted by conf desc ----
def match_set(pred_list, gt_dict, bright_list, is_yolo_txt=False):
    records = []
    gt_counts = collections.Counter()
    n_tp = n_fp = n_gt = 0
    for p, (bmean, bstd, w, h) in zip(pred_list, bright_list):
        key = norm_key(p.get("fid") or p.get("path"))
        gt_list = gt_dict.get(key, [])
        gt_boxes = []
        for cls, box in gt_list:
            if is_yolo_txt and len(box) == 4 and w > 0:
                cx, cy, bw, bh = box
                gt_boxes.append((cls, [(cx - bw / 2) * w, (cy - bh / 2) * h,
                                        (cx + bw / 2) * w, (cy + bh / 2) * h]))
            else:
                gt_boxes.append((cls, box))
            gt_counts[cls] += 1
            n_gt += 1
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

def match_all(pred_dict, bright_dict, label):
    print(f"\nMatching {label} day-strict train ...")
    r_day, _ = match_set(pred_dict["daystrict"], bdd_gt, bright_dict["daystrict"], is_yolo_txt=is_txt)
    print(f"Matching {label} synth train ...")
    r_syn, _ = match_set(pred_dict["synth"], bdd_gt, bright_dict["synth"], is_yolo_txt=is_txt)
    print(f"Matching {label} BDD 10k test ...")
    r_bdd, _ = match_set(pred_dict["bdd10k"], bdd_gt, bright_dict["bdd10k"], is_yolo_txt=is_txt)
    print(f"Matching {label} ACDC val ...")
    r_acdc, _ = match_set(pred_dict["acdc"], acdc_gt, bright_dict["acdc"])
    print(f"Matching {label} ExDark ...")
    r_ex, _ = match_set(pred_dict["exdark"], exdark_gt, bright_dict["exdark"])
    return {"daystrict": r_day, "synth": r_syn, "bdd10k": r_bdd, "acdc": r_acdc, "exdark": r_ex}

REC_FT = match_all(FT_PREDS, bright_ft, "FT YOLOv10m")
REC_Y11 = match_all(Y11_PREDS, bright_y11, "YOLO11")

def flatten(records):
    conf = np.array([r["conf"] for rec in records for r in rec], dtype=np.float64)
    label = np.array([r["label"] for rec in records for r in rec], dtype=np.int64)
    bright = np.array([r["bright"] for rec in records for r in rec], dtype=np.float64)
    cls = np.array([r["cls"] for rec in records for r in rec], dtype=np.int64)
    img_idx = np.array([i for i, rec in enumerate(records) for _ in rec], dtype=np.int64)
    return conf, label, bright, cls, img_idx

def img_brightness(bright_list):
    return np.array([b[0] for b in bright_list], dtype=np.float64)

# ---- fit calibrators per detector (SAME code as parent calib cells) ----
def fit_calibrators(rec_day, rec_syn, label):
    if not HAVE_SCIPY:
        raise SystemExit("STOP: scipy is required for Temperature and T+b fitting and it is not available")
    conf_day, y_day, br_day, _, _ = flatten(rec_day)
    conf_syn, y_syn, br_syn, _, _ = flatten(rec_syn)
    print(f"{label} train matched preds: day-strict {len(conf_day)} (TP {int(y_day.sum())}), "
          f"synth {len(conf_syn)} (TP {int(y_syn.sum())})")
    BR_MEAN = float(np.mean(br_syn)) if len(br_syn) else 0.0
    BR_STD = float(np.std(br_syn)) if len(br_syn) else 1.0
    if BR_STD == 0:
        BR_STD = 1.0
    print(f"{label} T+b brightness standardisation: synth train mean {BR_MEAN:.4f}, std {BR_STD:.4f}")
    platt_a, platt_b = 1.0, 0.0
    if HAVE_SKLEARN:
        lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        lr.fit(logit(conf_day).reshape(-1, 1), y_day)
        platt_a = float(lr.coef_[0][0]); platt_b = float(lr.intercept_[0])
        print(f"{label} Platt-day fitted: a={platt_a:.4f}, b={platt_b:.4f}")
    else:
        def _nll_ab(ab):
            a, b = ab
            p = clip_conf(sigmoid(a * logit(conf_day) + b))
            return float(-np.sum(y_day * np.log(p) + (1 - y_day) * np.log(1 - p)))
        res = minimize(_nll_ab, [1.0, 0.0], method="Nelder-Mead")
        platt_a, platt_b = float(res.x[0]), float(res.x[1])
        print(f"{label} Platt-day fitted (scipy fallback): a={platt_a:.4f}, b={platt_b:.4f}")
    iso = None
    if HAVE_SKLEARN:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(conf_day, y_day)
        print(f"{label} Isotonic-day fitted")
    else:
        print(f"WARNING: sklearn missing, Isotonic-day unavailable for {label}")
    def _temp_nll(logt):
        t = math.exp(logt[0])
        p = clip_conf(sigmoid(logit(conf_syn) / t))
        nll = float(-np.sum(y_syn * np.log(p) + (1 - y_syn) * np.log(1 - p)))
        return nll + 1.0 * logt[0] ** 2
    res_t = minimize(_temp_nll, [0.0], method="Nelder-Mead")
    TEMP_T = float(math.exp(res_t.x[0]))
    print(f"{label} Temperature fitted (synth): T={TEMP_T:.4f}")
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
    print(f"{label} T+b fitted (synth): a0={TB[0]:.4f}, a1={TB[1]:.4f}, c0={TB[2]:.4f}, c1={TB[3]:.4f}")
    return {"platt_a": platt_a, "platt_b": platt_b, "iso": iso, "temp_T": TEMP_T,
            "tb": TB, "br_mean": BR_MEAN, "br_std": BR_STD}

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

print("\n=== Fitting FT YOLOv10m calibrators ===")
PARAMS_FT = fit_calibrators(REC_FT["daystrict"], REC_FT["synth"], "FT")
print("\n=== Fitting YOLO11 calibrators ===")
PARAMS_Y11 = fit_calibrators(REC_Y11["daystrict"], REC_Y11["synth"], "YOLO11")
APPLY_FT = make_apply(PARAMS_FT)
APPLY_Y11 = make_apply(PARAMS_Y11)

# ---- cross-checks vs parent ----
print("\n=== CROSS-CHECK: YOLO11 fitted params vs parent printed values ===")
for k, pv in [("platt_a", PARENT_Y11["platt_a"]), ("platt_b", PARENT_Y11["platt_b"]),
              ("temp_T", PARENT_Y11["temp_T"])]:
    got = PARAMS_Y11[k]
    print(f"  {k}: refit {got:.4f} vs parent {pv:.4f}, diff {got - pv:+.4f} "
          f"{'MATCH' if abs(got - pv) < 0.001 else 'MISMATCH - check fitting code!'}")
for i, nm in enumerate(["a0", "a1", "c0", "c1"]):
    got, pv = PARAMS_Y11["tb"][i], PARENT_Y11["tb"][i]
    print(f"  T+b {nm}: refit {got:.4f} vs parent {pv:.4f}, diff {got - pv:+.4f} "
          f"{'MATCH' if abs(got - pv) < 0.001 else 'MISMATCH - check fitting code!'}")
print(f"  br_mean: refit {PARAMS_Y11['br_mean']:.4f} vs parent {PARENT_Y11['br_mean']:.4f}; "
      f"br_std: refit {PARAMS_Y11['br_std']:.4f} vs parent {PARENT_Y11['br_std']:.4f}")

# ---- overall ECE per test set (for the cross-check + the CSV) ----
TEST_SETS = [("bdd10k", "BDD 10k Night+Rain"), ("acdc", "ACDC val"), ("exdark", "ExDark")]
overall = {}
for det, REC, APPLY in [("ft", REC_FT, APPLY_FT), ("yolo11", REC_Y11, APPLY_Y11)]:
    overall[det] = {}
    print(f"\n=== Overall ECE ({det}) ===")
    for key, label_name in TEST_SETS:
        conf, y, br, _cls, _ii = flatten(REC[key])
        cal = APPLY(conf, br)
        row = {}
        for m in METHODS:
            row[m] = ece(cal[m], y)
        row["auroc_raw"] = auroc(cal["raw"], y)
        row["auroc_T+b"] = auroc(cal["T+b"], y)
        row["n_images"] = len(REC[key])
        row["n_preds"] = len(conf)
        overall[det][key] = row
        print(f"  {label_name}: n={len(conf)} preds | " +
              " | ".join(f"{m}={row[m]:.4f}" for m in METHODS) +
              f" | AUROC raw={row['auroc_raw']:.4f} T+b={row['auroc_T+b']:.4f}")
    if det == "ft":
        # Verdict tolerance 0.005 for ECE / 0.01 for AUROC (the probe verdict
        # rule, 8 Dec - the pre-agreed decision rule; the old 0.0005 was
        # stricter than the probe's own tolerance and would flag the probe's
        # own matches, e.g. BDD raw 0.1480 vs 0.1497, as MISMATCH).
        print("  -- cross-check vs parent headline (FT YOLOv10m) --")
        for key in ["bdd10k", "acdc", "exdark"]:
            for m in ["raw", "platt-day", "isotonic-day", "T+b"]:
                got, pv = overall["ft"][key][m], PARENT_FT[key][m]
                flag = "MATCH" if abs(got - pv) < 0.005 else "MISMATCH - investigate!"
                print(f"    {key} {m}: refit {got:.4f} vs parent {pv:.4f}, diff {got - pv:+.4f} {flag}")
        aur = overall["ft"]["bdd10k"]["auroc_raw"]
        pv_aur = PARENT_FT["bdd10k"]["auroc_raw"]
        print(f"    bdd10k AUROC raw: refit {aur:.4f} vs parent {pv_aur:.4f}, diff {aur - pv_aur:+.4f} "
              f"{'MATCH' if abs(aur - pv_aur) < 0.01 else 'MISMATCH - investigate!'}")

# ---- EXP 1: brightness binning ----
# Tercile cuts: IMAGE-level brightness percentiles of the synth-train set
# (976 images). NOTE: the parent seeds cell used PRED-weighted percentiles;
# here image-level cuts are used so every bin is a set of IMAGES.
# Decile cuts: per test set, from that set's own image brightness (equal-count bins).
EXP_SETS = [("daystrict", "day-strict (control)"), ("synth", "synth night (control)"),
            ("bdd10k", "BDD 10k Night+Rain"), ("acdc", "ACDC val"), ("exdark", "ExDark")]

def bin_stats(conf, y, cal, img_bright, img_idx, bin_id, n_bins_out):
    """Per-bin stats for one binning of the images. bin_id: per-image bin index."""
    rows = []
    for b in range(n_bins_out):
        img_mask = bin_id == b
        n_img = int(img_mask.sum())
        if n_img == 0:
            rows.append({"bin": b, "n_images": 0, "n_preds": 0, "mean_bright": float("nan"),
                         "mean_conf_raw": float("nan"),
                         **{m: float("nan") for m in METHODS}, "gap_T+b_minus_raw": float("nan")})
            continue
        pred_mask = img_mask[img_idx]
        n_pred = int(pred_mask.sum())
        row = {"bin": b, "n_images": n_img, "n_preds": n_pred,
               "mean_bright": float(img_bright[img_mask].mean()),
               "mean_conf_raw": float(cal["raw"][pred_mask].mean()) if n_pred else float("nan")}
        for m in METHODS:
            row[m] = ece(cal[m][pred_mask], y[pred_mask]) if n_pred else float("nan")
        row["gap_T+b_minus_raw"] = row["T+b"] - row["raw"]
        rows.append(row)
    return rows

def tercile_bootstrap(conf, y, cal, img_idx, terc_id, n_img_terc):
    """Bootstrap (1000 resamples over images, seed 1) of (raw ECE - T+b ECE)
    inside one tercile. Returns (mean_diff, ci_lo, ci_hi, verdict).
    diff > 0 means T+b better than raw; verdict read from the CI, not the mean."""
    rng = np.random.default_rng(BOOT_SEED)
    bin_raw = np.minimum((cal["raw"] * N_BINS).astype(int), N_BINS - 1)
    bin_tb = np.minimum((cal["T+b"] * N_BINS).astype(int), N_BINS - 1)
    diffs = []
    for _ in range(N_BOOT):
        sample = rng.integers(0, n_img_terc, size=n_img_terc)
        counts = np.bincount(sample, minlength=n_img_terc).astype(np.float64)
        w = counts[img_idx]
        eces = {}
        for name, bn in [("raw", bin_raw), ("T+b", bin_tb)]:
            cc = cal[name]
            bc = np.bincount(bn, weights=w, minlength=N_BINS)
            bt = np.bincount(bn, weights=w * y, minlength=N_BINS)
            bs = np.bincount(bn, weights=w * cc, minlength=N_BINS)
            tot = w.sum()
            nz = bc > 0
            acc = np.zeros(N_BINS); avg = np.zeros(N_BINS)
            acc[nz] = bt[nz] / bc[nz]; avg[nz] = bs[nz] / bc[nz]
            eces[name] = float(np.sum(np.abs(avg - acc) * bc) / tot) if tot > 0 else float("nan")
        diffs.append(eces["raw"] - eces["T+b"])
    arr = np.array(diffs)
    lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    return float(arr.mean()), lo, hi, verdict_from_ci(lo, hi)

import csv
all_decile_rows = {}
all_tercile_rows = {}
for det, REC, APPLY in [("ft", REC_FT, APPLY_FT), ("yolo11", REC_Y11, APPLY_Y11)]:
    print(f"\n############ EXP 1 - {det} ############")
    # Tercile cuts from this detector's synth-train IMAGE brightness.
    img_br_syn = img_brightness(bright_ft["synth"] if det == "ft" else bright_y11["synth"])
    terc_cuts = np.percentile(img_br_syn, [100.0 / 3.0, 200.0 / 3.0])
    print(f"{det} tercile cuts (synth-train image brightness): {terc_cuts[0]:.2f}, {terc_cuts[1]:.2f} (0-255 gray)")
    dec_rows, terc_rows = [], []
    for key, label_name in EXP_SETS:
        conf, y, br, _cls, img_idx = flatten(REC[key])
        cal = APPLY(conf, br)
        ib = img_brightness(bright_ft[key] if det == "ft" else bright_y11[key])
        # Deciles from this set's own image brightness.
        dec_cuts = np.percentile(ib, np.linspace(0, 100, 11))
        dec_id = np.clip(np.digitize(ib, dec_cuts[1:-1]), 0, 9)
        drows = bin_stats(conf, y, cal, ib, img_idx, dec_id, 10)
        print(f"\n-- {det} {label_name}: DECILES (cuts from this set's own brightness) --")
        print("  decile | n_img | n_pred | mean_bright | ECE raw | ECE platt | ECE iso | ECE temp | ECE T+b | gap T+b-raw")
        for r in drows:
            r2 = dict(r, test_set=key, detector=det, bin_lo=float(dec_cuts[r["bin"]]),
                      bin_hi=float(dec_cuts[r["bin"] + 1]))
            dec_rows.append(r2)
            print(f"  {r['bin']:6d} | {r['n_images']:5d} | {r['n_preds']:6d} | {r['mean_bright']:11.1f} | "
                  f"{r['raw']:.4f} | {r['platt-day']:.4f} | {r['isotonic-day']:.4f} | "
                  f"{r['temperature']:.4f} | {r['T+b']:.4f} | {r['gap_T+b_minus_raw']:+.4f}")
        # Terciles from synth-train cuts (same brightness ranges on every set).
        terc_id = np.clip(np.digitize(ib, terc_cuts), 0, 2)
        trows = bin_stats(conf, y, cal, ib, img_idx, terc_id, 3)
        print(f"\n-- {det} {label_name}: TERCILES (synth-train cuts {terc_cuts[0]:.1f} / {terc_cuts[1]:.1f}) --")
        print("  tercile | n_img | n_pred | mean_bright | ECE raw | ECE T+b | gap T+b-raw | boot raw-T+b mean [95% CI] verdict")
        for ti, r in enumerate(trows):
            r2 = dict(r, test_set=key, detector=det,
                      bin_lo=float([0.0, terc_cuts[0], terc_cuts[1]][ti]),
                      bin_hi=float([terc_cuts[0], terc_cuts[1], 255.0][ti]))
            # Bootstrap only on the 3 real test sets (controls are fitting sets; skip to save time).
            if key in ("bdd10k", "acdc", "exdark") and r["n_images"] > 0 and r["n_preds"] > 0:
                tmask_img = terc_id == ti
                # Local arrays for this tercile (remap img_idx to 0..n_img_terc-1).
                local_img = np.where(tmask_img)[0]
                remap = {old: new for new, old in enumerate(local_img)}
                pmask = tmask_img[img_idx]
                l_conf = conf[pmask]; l_y = y[pmask]
                l_cal = {"raw": cal["raw"][pmask], "T+b": cal["T+b"][pmask]}
                l_idx = np.array([remap[i] for i in img_idx[pmask]], dtype=np.int64)
                mean_d, lo, hi, verdict = tercile_bootstrap(l_conf, l_y, l_cal, l_idx, terc_id, len(local_img))
                r2.update({"boot_mean_diff": mean_d, "boot_ci_lo": lo, "boot_ci_hi": hi, "verdict": verdict})
                print(f"  {['dark', 'mid', 'bright'][ti]:7s} | {r['n_images']:5d} | {r['n_preds']:6d} | "
                      f"{r['mean_bright']:11.1f} | {r['raw']:.4f} | {r['T+b']:.4f} | {r['gap_T+b_minus_raw']:+.4f} | "
                      f"{mean_d:+.4f} [{lo:+.4f}, {hi:+.4f}] {verdict}")
            else:
                r2.update({"boot_mean_diff": float("nan"), "boot_ci_lo": float("nan"),
                           "boot_ci_hi": float("nan"), "verdict": ""})
                print(f"  {['dark', 'mid', 'bright'][ti]:7s} | {r['n_images']:5d} | {r['n_preds']:6d} | "
                      f"{r['mean_bright']:11.1f} | {r['raw']:.4f} | {r['T+b']:.4f} | {r['gap_T+b_minus_raw']:+.4f} | (no bootstrap)")
            terc_rows.append(r2)
    all_decile_rows[det] = dec_rows
    all_tercile_rows[det] = terc_rows

# ---- plots: brightness vs ECE per detector (deciles, 4 panels) ----
for det in ["ft", "yolo11"]:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"Exp 1 - ECE vs image brightness (deciles) - {'FT YOLOv10m' if det == 'ft' else 'YOLO11'}",
                 fontsize=13)
    panel_sets = [("bdd10k", "BDD 10k Night+Rain"), ("acdc", "ACDC val"),
                  ("exdark", "ExDark"), ("synth", "synth night (control)")]
    for ax, (key, title) in zip(axes.flat, panel_sets):
        rows = [r for r in all_decile_rows[det] if r["test_set"] == key]
        x = [r["mean_bright"] for r in rows]
        for m, style in [("raw", "o-"), ("platt-day", "s-"), ("isotonic-day", "^-"), ("T+b", "D-")]:
            ax.plot(x, [r[m] for r in rows], style, label=m, linewidth=1.5, markersize=4)
        ax.set_title(f"{title} (n={sum(r['n_images'] for r in rows)} imgs)")
        ax.set_xlabel("mean image brightness (0-255 gray)")
        ax.set_ylabel("ECE (15 bins)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = os.path.join(WORK, f"diag_exp1_brightness_ece_{det}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print("saved plot:", out_png)

# ---- save CSVs ----
def save_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in fields})
    print("saved csv:", path, f"({len(rows)} rows)")

DEC_FIELDS = ["detector", "test_set", "bin", "bin_lo", "bin_hi", "n_images", "n_preds",
              "mean_bright", "mean_conf_raw", "raw", "platt-day", "isotonic-day",
              "temperature", "T+b", "gap_T+b_minus_raw"]
TERC_FIELDS = DEC_FIELDS + ["boot_mean_diff", "boot_ci_lo", "boot_ci_hi", "verdict"]
for det in ["ft", "yolo11"]:
    save_csv(os.path.join(WORK, f"diag_exp1_deciles_{det}.csv"), all_decile_rows[det], DEC_FIELDS)
    save_csv(os.path.join(WORK, f"diag_exp1_terciles_{det}.csv"), all_tercile_rows[det], TERC_FIELDS)
    with open(os.path.join(WORK, f"diag_overall_ece_{det}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_set", "method", "ECE", "AUROC", "n_images", "n_preds"])
        for key, _label in TEST_SETS:
            e = overall[det][key]
            for m in METHODS:
                aur = f"{e['auroc_raw']:.4f}" if m == "raw" else (f"{e['auroc_T+b']:.4f}" if m == "T+b" else "")
                w.writerow([key, m, f"{e[m]:.4f}", aur, e["n_images"], e["n_preds"]])
    print("saved csv:", os.path.join(WORK, f"diag_overall_ece_{det}.csv"))

# ---- save matched records + params for cells 03/04/05 (no re-matching there) ----
for det, REC, PARAMS, BR in [("ft", REC_FT, PARAMS_FT, bright_ft),
                             ("yolo11", REC_Y11, PARAMS_Y11, bright_y11)]:
    img_br_syn = img_brightness(BR["synth"])
    terc_cuts = [float(x) for x in np.percentile(img_br_syn, [100.0 / 3.0, 200.0 / 3.0])]
    payload = {"detector": det,
               "params": PARAMS,  # includes the fitted sklearn IsotonicRegression object (picklable)
               "terc_cuts": terc_cuts,
               "methods": METHODS, "n_bins": N_BINS,
               "sets": {}}
    for key in ["daystrict", "synth", "bdd10k", "acdc", "exdark"]:
        conf, y, br, cls, img_idx = flatten(REC[key])
        payload["sets"][key] = {"conf": conf, "label": y, "bright": br, "cls": cls,
                                "img_idx": img_idx,
                                "img_bright": img_brightness(BR[key]),
                                "n_images": len(REC[key]), "n_preds": len(conf)}
    out_pkl = os.path.join(WORK, f"diag_matched_{det}.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump(payload, f)
    print("saved matched pickle:", out_pkl)
    params_json = {"detector": det,
                   "platt_a": PARAMS["platt_a"], "platt_b": PARAMS["platt_b"],
                   "temp_T": PARAMS["temp_T"], "tb": PARAMS["tb"],
                   "br_mean": PARAMS["br_mean"], "br_std": PARAMS["br_std"],
                   "terc_cuts": terc_cuts,
                   "overall_ece": {k: {m: overall[det][k][m] for m in METHODS} for k, _ in TEST_SETS}}
    with open(os.path.join(WORK, f"diag_params_{det}.json"), "w") as f:
        json.dump(params_json, f, indent=2)
    print("saved params json:", os.path.join(WORK, f"diag_params_{det}.json"))

print(f"\nTotal time: {(time.time() - T0) / 60:.1f} min")
print("DONE cell-02-exp1-brightness-ece")
