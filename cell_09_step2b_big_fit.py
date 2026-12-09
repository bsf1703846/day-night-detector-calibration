# Sequel Step 2b cell 09 - LARGER mixed fit (300/set) + noise (run ONCE)
# Question: does fitting T+b on a LARGER MIXED real-night sample (300 images
# each from ACDC, ExDark, BDD Night+Rain - 900 total) beat raw on ALL THREE
# held-out test sets - and does a bigger fit help vs cell_07's 150/set fits?
# Variants (per detector, fitted separately): (1) raw; (2) T+b-global-synth (v5
# params, baseline); (3) T+b-mixed-fit-900 (standard brightness-only T+b fitted
# on the 900-image mixed fit subset); (4) T+b-noise-900 (logT/b depend on
# brightness z AND lap_dark_std z, 6 params); (5) T+b-mixed-fit-150 (cell_07's
# fitted params, read from diag_step2_params.json - SAME params, evaluated on
# cell_09's held-out test sets); (6) T+b-noise-150 (cell_07's fitted params,
# same); (7) T+b-ACDC-fit-DIAGNOSTIC (refit exactly as in Exp 3 on ALL ACDC
# images - IN-SAMPLE for ACDC, reference ONLY, never a method; only its
# ExDark/BDD transfer columns are informative).
# KEY DESIGN DECISION - SUPERSET fit set: cell_09's fit set is cell_07's 150
# images per set (seed 1, from diag_step2_params.json) PLUS 150 more per set
# drawn plain random with seed 2 from the remaining pool. So cell_09's test
# set is a STRICT SUBSET of cell_07's test set, and cell_07's params are 100%
# held-out on it - the 900-vs-150 head-to-head is on identical, fully held-out
# data. The cell asserts the superset property, disjointness, and sizes.
# CRITICAL VALIDITY RULE: the fit set (300/set) is DISJOINT from the test set.
# Evaluation is ONLY on held-out images. Any violation STOPs the cell.
# Data join: lap_dark_std per image comes from diag_exp5_image_stats.csv, joined
# to the matched pickles via the YOLO11 pred pickles' basenames (same expression
# cell_05 used to write the CSV). Join verified by hard STOPs (see below).
# The 5 ExDark images with NaN lap_dark_std are EXCLUDED from the entire Step 2b
# (fit pool + test, all variants) so every method is judged on identical sets.
# Cell_07 params are loaded from diag_step2_params.json and STRICTLY validated
# (keys, lengths, finite params, stds > 0, fit indices in range, no duplicates);
# a missing or malformed file STOPs the cell - never silently proceeds.
# Bootstrap (1000 resamples, seed 1, over held-out test images): raw vs
# mixed-fit-900, raw vs noise-900, global vs mixed-fit-900, mixed-fit-150 vs
# mixed-fit-900, noise-150 vs noise-900. Verdicts from CIs.
# Success criterion (plan): win or tie raw ECE on ALL THREE test sets.
# ACDC WEAKNESS: 406 total images means 300 fit leaves only 106 test images -
# the ACDC verdict will be weaker still than cell_07's (256 test images).
# Loads diag_matched_{ft,yolo11}.pkl + diag_exp5_image_stats.csv + YOLO11 pred
# pickles + diag_step2_params.json from /kaggle/working (no re-matching, no
# images needed).
# Saves: diag_step2b_big_fit.csv, diag_step2b_params.json.
# Expected runtime: ~2-4 min (estimate; 3 fits x 2 detectors + 30 bootstraps).

import os, sys, glob, json, pickle, re, math, subprocess, time
import collections

T0 = time.time()
print("Sequel Step 2b cell 09 - larger mixed fit (300/set) + noise - starting")
WORK = "/kaggle/working"
N_BINS = 15
N_BOOT = 1000
BOOT_SEED = 1
SPLIT_SEED = 2          # additional draw (150 more per set)
CELL07_SPLIT_SEED = 1
N_FIT_PER_SET = 300
N_FIT_CELL07_PER_SET = 150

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
import numpy as np
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression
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
if not HAVE_SCIPY:
    raise SystemExit("STOP: scipy is required for T+b fitting and it is not available")

# ---- PURE FUNCTIONS (testable locally; no data loading below this line) ----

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

def verdict_from_ci(lo, hi):
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "none"

# ---- T+b fitting (SAME objective as parent/cell_04: sum NLL + 1.0*(a1^2+c1^2) + 0.01*(a0^2+c0^2)) ----
def fit_tb(conf, y, bright, br_mean, br_std, label):
    z = (bright - br_mean) / br_std
    lg = logit(conf)
    def _tb_nll(params):
        a0, a1, c0, c1 = params
        logt = a0 + a1 * z
        b = c0 + c1 * z
        p = clip_conf(sigmoid((lg + b) / np.exp(np.clip(logt, -3, 3))))
        nll = float(-np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
        return nll + 1.0 * (a1 ** 2 + c1 ** 2) + 0.01 * (a0 ** 2 + c0 ** 2)
    best = None
    for start in ([0.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0]):
        r = minimize(_tb_nll, start, method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    tb = [float(x) for x in best.x]
    print(f"  fit {label}: n={len(conf)} preds, a0={tb[0]:.4f}, a1={tb[1]:.4f}, "
          f"c0={tb[2]:.4f}, c1={tb[3]:.4f} (z from mean {br_mean:.2f} / std {br_std:.2f})")
    return tb

def apply_tb(conf, bright, tb, br_mean, br_std):
    z = (bright - br_mean) / br_std
    logt = tb[0] + tb[1] * z
    b = tb[2] + tb[3] * z
    return clip_conf(sigmoid((logit(conf) + b) / np.exp(np.clip(logt, -3, 3))))

# ---- Noise-conditioned T+b (6 params): logT/b depend on brightness z AND lap_dark_std z ----
# Objective: sum NLL + 1.0*(a1^2+a2^2+c1^2+c2^2) + 0.01*(a0^2+c0^2).
def fit_tb6(conf, y, bright, noise, br_mean, br_std, nz_mean, nz_std, label):
    z_br = (bright - br_mean) / br_std
    z_nz = (noise - nz_mean) / nz_std
    lg = logit(conf)
    def _tb6_nll(params):
        a0, a1, a2, c0, c1, c2 = params
        logt = a0 + a1 * z_br + a2 * z_nz
        b = c0 + c1 * z_br + c2 * z_nz
        p = clip_conf(sigmoid((lg + b) / np.exp(np.clip(logt, -3, 3))))
        nll = float(-np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
        return nll + 1.0 * (a1 ** 2 + a2 ** 2 + c1 ** 2 + c2 ** 2) + 0.01 * (a0 ** 2 + c0 ** 2)
    best = None
    for start in ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                  [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.5, 0.0, 0.0, 0.0]):
        r = minimize(_tb6_nll, start, method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    tb = [float(x) for x in best.x]
    print(f"  fit {label}: n={len(conf)} preds, a0={tb[0]:.4f}, a1={tb[1]:.4f}, a2={tb[2]:.4f}, "
          f"c0={tb[3]:.4f}, c1={tb[4]:.4f}, c2={tb[5]:.4f} "
          f"(z_br from mean {br_mean:.2f} / std {br_std:.2f}; "
          f"z_nz from mean {nz_mean:.2f} / std {nz_std:.2f})")
    return tb

def apply_tb6(conf, bright, noise, tb, br_mean, br_std, nz_mean, nz_std):
    z_br = (bright - br_mean) / br_std
    z_nz = (noise - nz_mean) / nz_std
    logt = tb[0] + tb[1] * z_br + tb[2] * z_nz
    b = tb[3] + tb[4] * z_br + tb[5] * z_nz
    return clip_conf(sigmoid((logit(conf) + b) / np.exp(np.clip(logt, -3, 3))))

def bootstrap_diff(conf, y, img_idx, n_img, cal_a, cal_b, label_a, label_b):
    """Paired bootstrap of (ECE_a - ECE_b) over images. diff > 0 means B is better.
    img_idx must be LOCAL indices in [0, n_img) for the image subset being tested."""
    rng = np.random.default_rng(BOOT_SEED)
    bin_a = np.minimum((cal_a * N_BINS).astype(int), N_BINS - 1)
    bin_b = np.minimum((cal_b * N_BINS).astype(int), N_BINS - 1)
    def ece_w(bn, cc, w):
        bc = np.bincount(bn, weights=w, minlength=N_BINS)
        bt = np.bincount(bn, weights=w * y, minlength=N_BINS)
        bs = np.bincount(bn, weights=w * cc, minlength=N_BINS)
        tot = w.sum()
        nz = bc > 0
        acc = np.zeros(N_BINS); avg = np.zeros(N_BINS)
        acc[nz] = bt[nz] / bc[nz]; avg[nz] = bs[nz] / bc[nz]
        return float(np.sum(np.abs(avg - acc) * bc) / tot) if tot > 0 else float("nan")
    diffs = []
    for _ in range(N_BOOT):
        sample = rng.integers(0, n_img, size=n_img)
        counts = np.bincount(sample, minlength=n_img).astype(np.float64)
        w = counts[img_idx]
        diffs.append(ece_w(bin_a, cal_a, w) - ece_w(bin_b, cal_b, w))
    arr = np.array(diffs)
    lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    v = verdict_from_ci(lo, hi)
    print(f"  bootstrap {label_a} ECE - {label_b} ECE: mean {float(arr.mean()):+.4f}, "
          f"95% CI [{lo:+.4f}, {hi:+.4f}] -> {label_b} {v} than {label_a}")
    return float(arr.mean()), lo, hi, v

def load_pred_paths(path, label):
    if not os.path.exists(path):
        raise SystemExit(f"STOP: pred pickle not found: {path}")
    with open(path, "rb") as f:
        d = pickle.load(f)
    plist = d["preds"] if isinstance(d, dict) and "preds" in d else d
    print(f"loaded {label}: {len(plist)} images")
    return plist

def build_noise_join(csv_path, pred_paths_by_set, expected_counts):
    """Join lap_dark_std from the cell_05 CSV to image indices via YOLO11 pred
    pickle basenames. Returns (noise_by_set, basenames_by_set, csv_counts).
    Hard STOPs: missing CSV, per-set row-count mismatch, duplicate (set, image)
    keys, any image without a CSV row. Blank lap_dark_std -> NaN."""
    import csv as _csv
    if not os.path.exists(csv_path):
        raise SystemExit(f"STOP: image-stats CSV not found: {csv_path}")
    csv_map = {}
    csv_counts = {}
    with open(csv_path, newline="") as f:
        r = _csv.DictReader(f)
        for row in r:
            key = (row["test_set"], row["image"])
            if key in csv_map:
                raise SystemExit(f"STOP: duplicate (test_set, image) in CSV: {key}")
            csv_map[key] = row
            csv_counts[row["test_set"]] = csv_counts.get(row["test_set"], 0) + 1
    for k, exp in expected_counts.items():
        got = csv_counts.get(k, 0)
        if got != exp:
            raise SystemExit(f"STOP: CSV rows for {k}: {got}, expected {exp}")
    print(f"CSV {os.path.basename(csv_path)}: row counts OK {csv_counts}, no duplicate keys")
    noise_by_set = {}
    basenames_by_set = {}
    for key, plist in pred_paths_by_set.items():
        noise = np.full(len(plist), np.nan, dtype=np.float64)
        bases = []
        for i, p in enumerate(plist):
            base = os.path.basename(str(p.get("path") or p.get("fid") or ""))
            bases.append(base)
            row = csv_map.get((key, base))
            if row is None:
                raise SystemExit(f"STOP: no CSV row for set {key} image {i} basename {base!r}")
            v = (row.get("lap_dark_std") or "").strip()
            noise[i] = float(v) if v != "" else float("nan")
        noise_by_set[key] = noise
        basenames_by_set[key] = bases
        n_nan = int(np.isnan(noise).sum())
        print(f"join {key}: {len(plist)} images, lap_dark_std NaN: {n_nan}")
    return noise_by_set, basenames_by_set, csv_counts

def make_split_superset(n_images, cell07_fit_idx, n_fit_total, excluded, seed):
    """Fit/test split where the fit set is a SUPERSET of cell_07's fit set:
    cell_07's fit indices plus (n_fit_total - len(cell07_fit)) more drawn plain
    random (seed) from the remaining pool. Returns (fit_idx, test_idx) as sorted
    lists of Python ints. Deterministic for a fixed seed. Asserts sizes,
    disjointness, the superset property, and that the union covers the pool
    minus exclusions."""
    cell07 = [int(x) for x in cell07_fit_idx]
    if len(set(cell07)) != len(cell07):
        raise SystemExit("STOP: duplicate indices in cell_07 fit set")
    if any(i < 0 or i >= n_images for i in cell07):
        raise SystemExit("STOP: cell_07 fit index out of range")
    excl = set(int(x) for x in excluded)
    if set(cell07) & excl:
        raise SystemExit("STOP: cell_07 fit index is in the NaN-excluded set")
    if len(cell07) > n_fit_total:
        raise SystemExit(f"STOP: cell_07 fit {len(cell07)} > n_fit_total {n_fit_total}")
    pool = [i for i in range(n_images) if i not in excl]
    remaining = [i for i in pool if i not in set(cell07)]
    n_extra = n_fit_total - len(cell07)
    if n_extra > len(remaining):
        raise SystemExit(f"STOP: remaining pool {len(remaining)} < n_extra {n_extra}")
    rng = np.random.default_rng(seed)
    perm = [int(x) for x in rng.permutation(remaining)]
    extra = perm[:n_extra]
    fit_idx = sorted(set(cell07) | set(extra))
    test_idx = sorted(set(pool) - set(fit_idx))
    assert len(fit_idx) == n_fit_total and len(test_idx) == len(pool) - n_fit_total
    assert len(set(fit_idx) & set(test_idx)) == 0
    assert sorted(fit_idx + test_idx) == sorted(pool)
    assert set(cell07) <= set(fit_idx)
    return fit_idx, test_idx

def _finite_num(x):
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False

def load_cell07_params(path):
    """Load + strictly validate cell_07's diag_step2_params.json. Returns the
    parsed dict. STOPs (SystemExit) on any missing/malformed content - never
    silently proceeds with guessed params."""
    if not os.path.exists(path):
        raise SystemExit(f"STOP: cell_07 params JSON not found: {path} - run cell_07 first")
    with open(path) as f:
        try:
            d = json.load(f)
        except Exception as e:
            raise SystemExit(f"STOP: cell_07 params JSON does not parse: {e}")
    if not isinstance(d, dict):
        raise SystemExit("STOP: cell_07 params JSON is not an object")
    for k in ("split_seed", "n_fit_per_set", "split", "detectors"):
        if k not in d:
            raise SystemExit(f"STOP: cell_07 params JSON missing top-level key: {k}")
    if d["split_seed"] != CELL07_SPLIT_SEED:
        raise SystemExit(f"STOP: cell_07 params JSON split_seed={d['split_seed']}, expected {CELL07_SPLIT_SEED}")
    if d["n_fit_per_set"] != N_FIT_CELL07_PER_SET:
        raise SystemExit(f"STOP: cell_07 params JSON n_fit_per_set={d['n_fit_per_set']}, expected {N_FIT_CELL07_PER_SET}")
    for key in ("bdd10k", "acdc", "exdark"):
        if key not in d["split"]:
            raise SystemExit(f"STOP: cell_07 params JSON split missing set: {key}")
        fi = d["split"][key].get("fit_idx")
        if not isinstance(fi, list) or len(fi) != N_FIT_CELL07_PER_SET:
            raise SystemExit(f"STOP: cell_07 params JSON {key} fit_idx length != {N_FIT_CELL07_PER_SET}")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in fi):
            raise SystemExit(f"STOP: cell_07 params JSON {key} fit_idx has non-integer entries")
        if len(set(fi)) != len(fi):
            raise SystemExit(f"STOP: cell_07 params JSON {key} fit_idx has duplicates")
    for det in ("ft", "yolo11"):
        if det not in d["detectors"]:
            raise SystemExit(f"STOP: cell_07 params JSON detectors missing: {det}")
        pd = d["detectors"][det]
        for k in ("mixed_tb", "mixed_br_mean", "mixed_br_std", "noise_tb",
                  "noise_br_mean", "noise_br_std", "noise_nz_mean", "noise_nz_std",
                  "diag_tb", "diag_br_mean", "diag_br_std"):
            if k not in pd:
                raise SystemExit(f"STOP: cell_07 params JSON {det} missing key: {k}")
        for k, n in (("mixed_tb", 4), ("noise_tb", 6), ("diag_tb", 4)):
            v = pd[k]
            if not isinstance(v, list) or len(v) != n or any(not _finite_num(x) for x in v):
                raise SystemExit(f"STOP: cell_07 params JSON {det} {k} must be {n} finite numbers")
        for k in ("mixed_br_mean", "mixed_br_std", "noise_br_mean", "noise_br_std",
                  "noise_nz_mean", "noise_nz_std", "diag_br_mean", "diag_br_std"):
            if not _finite_num(pd[k]):
                raise SystemExit(f"STOP: cell_07 params JSON {det} {k} is not finite")
        for k in ("mixed_br_std", "noise_br_std", "noise_nz_std", "diag_br_std"):
            if float(pd[k]) <= 0:
                raise SystemExit(f"STOP: cell_07 params JSON {det} {k} must be > 0, got {pd[k]}")
    print(f"loaded + validated cell_07 params JSON: {path}")
    return d

# ---- END PURE FUNCTIONS ----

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

# ---- image paths (YOLO11 pred pickles, same 13,453 images for both detectors) ----
PRED_FILES = {
    "daystrict": "yolo11_daystrict_preds.pkl",
    "synth": "yolo11_synth_preds.pkl",
    "bdd10k": "yolo11_10k_preds.pkl",
    "acdc": "yolo11_acdc_preds.pkl",
    "exdark": "yolo11_exdark_preds.pkl",
}
EXPECTED_IMG = {"daystrict": 346, "synth": 976, "bdd10k": 4381, "acdc": 406, "exdark": 7344}
PATHS = {}
for k, fn in PRED_FILES.items():
    plist = load_pred_paths(os.path.join(WORK, fn), f"YOLO11 {k}")
    if len(plist) != EXPECTED_IMG[k]:
        raise SystemExit(f"STOP: {k} paths: {len(plist)} images, expected {EXPECTED_IMG[k]}")
    PATHS[k] = plist

# ---- join lap_dark_std from the cell_05 CSV ----
TEST_SETS = [("bdd10k", "BDD 10k Night+Rain"), ("acdc", "ACDC val"), ("exdark", "ExDark")]
NOISE_BY_SET, BASES_BY_SET, _CSV_COUNTS = build_noise_join(
    os.path.join(WORK, "diag_exp5_image_stats.csv"),
    {k: PATHS[k] for k, _ in TEST_SETS},
    EXPECTED_IMG)

# ---- cross-check the join: CSV mean_bright must equal matched img_bright ----
# (cell_05 wrote M_FT img_bright into the CSV, so this tests that the matched
# pickle's image order is the pred pickle's order. Any misalignment -> STOP.)
import csv as _csv2
_csv_bright = {}
with open(os.path.join(WORK, "diag_exp5_image_stats.csv"), newline="") as f:
    for row in _csv2.DictReader(f):
        _csv_bright[(row["test_set"], row["image"])] = float(row["mean_bright"])
_max_diff = 0.0
for key, _ in TEST_SETS:
    ib = M_FT["sets"][key]["img_bright"]
    for i, base in enumerate(BASES_BY_SET[key]):
        _max_diff = max(_max_diff, abs(_csv_bright[(key, base)] - float(ib[i])))
print(f"join cross-check: max |CSV mean_bright - matched img_bright| = {_max_diff:.6f}")
if _max_diff > 0.01:
    raise SystemExit("STOP: join cross-check failed - image order mismatch between "
                     "matched pickle and pred pickle (see design §4)")

# ---- NaN lap_dark_std: exclude those images from the ENTIRE Step 2b ----
NAN_IDX = {}
NAN_BASES = {}
for key, _ in TEST_SETS:
    nz = NOISE_BY_SET[key]
    idx = [int(i) for i in np.where(np.isnan(nz))[0]]
    NAN_IDX[key] = idx
    NAN_BASES[key] = [BASES_BY_SET[key][i] for i in idx]
    print(f"NaN lap_dark_std in {key}: {len(idx)} images (excluded from fit pool + test)")
print(f"excluded NaN basenames: {NAN_BASES}")

# ---- cell_07 params (fit indices + fitted params): load + strictly validate ----
C07 = load_cell07_params(os.path.join(WORK, "diag_step2_params.json"))

# ---- fit/test split: cell_07's 150/set + 150 more per set (seed 2), disjoint ----
SPLIT = {}
for key, _ in TEST_SETS:
    n_img = M_FT["sets"][key]["n_images"]
    if M_Y11["sets"][key]["n_images"] != n_img:
        raise SystemExit(f"STOP: n_images mismatch FT vs YOLO11 for {key}")
    c07_fit = [int(x) for x in C07["split"][key]["fit_idx"]]
    fit_idx, test_idx = make_split_superset(n_img, c07_fit, N_FIT_PER_SET, NAN_IDX[key], SPLIT_SEED)
    SPLIT[key] = {"fit": fit_idx, "test": test_idx, "cell07_fit": c07_fit}
    ib = M_FT["sets"][key]["img_bright"]
    print(f"split {key}: n_images={n_img}, fit={len(fit_idx)} (cell_07's {len(c07_fit)} + "
          f"{len(fit_idx) - len(c07_fit)} new, seed {SPLIT_SEED}), test={len(test_idx)} "
          f"(excluded NaN: {len(NAN_IDX[key])}); "
          f"mean bright fit={float(np.mean(ib[fit_idx])):.2f}, "
          f"test={float(np.mean(ib[test_idx])):.2f}")

import csv
result_rows = []   # (detector, test_set, method, ECE, n_preds)
boot_rows = []     # (detector, test_set, comparison, mean_diff, ci_lo, ci_hi, verdict)
params_out = {"split_seed": SPLIT_SEED, "cell07_split_seed": CELL07_SPLIT_SEED,
              "n_fit_per_set": N_FIT_PER_SET, "n_fit_cell07_per_set": N_FIT_CELL07_PER_SET,
              "superset_of_cell07": True, "cell07_params_file": "diag_step2_params.json",
              "excluded_nan_basenames": NAN_BASES, "split": {}, "detectors": {}}

for det, M in [("ft", M_FT), ("yolo11", M_Y11)]:
    print(f"\n############ STEP 2b - {det} ############")
    APPLY = make_apply(M["params"])
    P = M["params"]
    print(f"{det} global synth T+b (v5 baseline): a0={P['tb'][0]:.4f}, a1={P['tb'][1]:.4f}, "
          f"c0={P['tb'][2]:.4f}, c1={P['tb'][3]:.4f} "
          f"(z from mean {P['br_mean']:.2f} / std {P['br_std']:.2f})")
    # --- per-set arrays + fit/test masks ---
    S = {}
    for key, _ in TEST_SETS:
        s = M["sets"][key]
        n_img = s["n_images"]
        is_fit_img = np.zeros(n_img, dtype=bool)
        is_fit_img[SPLIT[key]["fit"]] = True
        is_test_img = np.zeros(n_img, dtype=bool)
        is_test_img[SPLIT[key]["test"]] = True
        noise_img = NOISE_BY_SET[key]
        S[key] = {
            "conf": s["conf"], "y": s["label"], "br": s["bright"],
            "noise": noise_img[s["img_idx"]],
            "img_idx": s["img_idx"], "n_images": n_img,
            "fit_mask": is_fit_img[s["img_idx"]],
            "test_mask": is_test_img[s["img_idx"]],
        }
        # test-local image indices for the bootstrap (0..n_test-1)
        pos = {orig: k for k, orig in enumerate(SPLIT[key]["test"])}
        S[key]["test_local_idx"] = np.array(
            [pos[int(i)] for i in s["img_idx"][S[key]["test_mask"]]], dtype=np.int64)
    # --- pooled fit subset (all 3 sets, 900 images) ---
    fit_conf = np.concatenate([S[k]["conf"][S[k]["fit_mask"]] for k, _ in TEST_SETS])
    fit_y = np.concatenate([S[k]["y"][S[k]["fit_mask"]] for k, _ in TEST_SETS])
    fit_br = np.concatenate([S[k]["br"][S[k]["fit_mask"]] for k, _ in TEST_SETS])
    fit_nz = np.concatenate([S[k]["noise"][S[k]["fit_mask"]] for k, _ in TEST_SETS])
    if bool(np.isnan(fit_nz).any()):
        raise SystemExit("STOP: NaN lap_dark_std in the fit subset - exclusion failed")
    print(f"{det} fit subset: {len(fit_conf)} preds over "
          f"{sum(len(SPLIT[k]['fit']) for k, _ in TEST_SETS)} images")
    # --- standardisation: PER-PRED over the fit subset (cell_02 convention) ---
    br_mean = float(np.mean(fit_br)); br_std = float(np.std(fit_br)) or 1.0
    nz_mean = float(np.mean(fit_nz)); nz_std = float(np.std(fit_nz)) or 1.0
    print(f"{det} fit-subset standardisation (per-pred): br mean {br_mean:.2f} / std {br_std:.2f}; "
          f"noise mean {nz_mean:.2f} / std {nz_std:.2f}")
    # --- (3) mixed-fit-900 T+b (brightness-only) ---
    tb_mixed900 = fit_tb(fit_conf, fit_y, fit_br, br_mean, br_std, "mixed real-night fit 900")
    # --- (4) noise-conditioned T+b-900 (6 params) ---
    tb_noise900 = fit_tb6(fit_conf, fit_y, fit_br, fit_nz,
                          br_mean, br_std, nz_mean, nz_std, "mixed real-night fit 900 + noise")
    # --- (5-6) cell_07 params (150-fit), read from JSON - no refitting ---
    c07 = C07["detectors"][det]
    print(f"{det} cell_07 params (150-fit, from diag_step2_params.json): "
          f"mixed a0={c07['mixed_tb'][0]:.4f}, a1={c07['mixed_tb'][1]:.4f}, "
          f"c0={c07['mixed_tb'][2]:.4f}, c1={c07['mixed_tb'][3]:.4f} "
          f"(z from mean {c07['mixed_br_mean']:.2f} / std {c07['mixed_br_std']:.2f}); "
          f"noise a0={c07['noise_tb'][0]:.4f}, a1={c07['noise_tb'][1]:.4f}, a2={c07['noise_tb'][2]:.4f}, "
          f"c0={c07['noise_tb'][3]:.4f}, c1={c07['noise_tb'][4]:.4f}, c2={c07['noise_tb'][5]:.4f} "
          f"(z_br {c07['noise_br_mean']:.2f}/{c07['noise_br_std']:.2f}; "
          f"z_nz {c07['noise_nz_mean']:.2f}/{c07['noise_nz_std']:.2f})")
    # --- (7) DIAGNOSTIC ONLY: refit T+b on ALL ACDC images, exactly as in Exp 3 ---
    # Per-IMAGE standardisation (Exp 3 convention), NOT per-pred. In-sample for
    # ACDC: its ACDC column proves nothing; only ExDark/BDD transfer is informative.
    S_acdc = M["sets"]["acdc"]
    acdc_br_mean = float(np.mean(S_acdc["img_bright"]))
    acdc_br_std = float(np.std(S_acdc["img_bright"])) or 1.0
    print(f"{det} DIAGNOSTIC-ONLY fit: T+b fitted ON ACDC val itself "
          f"(in-sample; z from ACDC per-image mean {acdc_br_mean:.2f} / std {acdc_br_std:.2f}; "
          f"Exp 3 printed 100.87 / 37.20).")
    print("  This is NOT a method - it only measures how much real-night fitting would help transfer.")
    tb_diag = fit_tb(S_acdc["conf"], S_acdc["label"], S_acdc["bright"],
                     acdc_br_mean, acdc_br_std, "ACDC val (DIAGNOSTIC)")
    # Cross-check: the diagnostic does not depend on the split, so it must
    # reproduce cell_07's stored diag params. Warn (do not STOP) on a mismatch.
    stored_diag = [float(x) for x in c07["diag_tb"]]
    diag_diff = max(abs(a - b) for a, b in zip(tb_diag, stored_diag))
    print(f"  diagnostic refit vs cell_07 stored diag params: max abs diff = {diag_diff:.6f}")
    if diag_diff > 1e-3:
        print("  WARNING: diagnostic refit differs from cell_07's stored diag params by > 1e-3 - "
              "check the data order; the verdicts do not depend on this.")
    params_out["detectors"][det] = {
        "mixed_tb_900": tb_mixed900, "mixed_br_mean_900": br_mean, "mixed_br_std_900": br_std,
        "noise_tb_900": tb_noise900, "noise_br_mean_900": br_mean, "noise_br_std_900": br_std,
        "noise_nz_mean_900": nz_mean, "noise_nz_std_900": nz_std,
        "diag_tb": tb_diag, "diag_br_mean": acdc_br_mean, "diag_br_std": acdc_br_std,
        "diag_max_abs_diff_vs_cell07": float(diag_diff),
        "cell07_mixed_tb": [float(x) for x in c07["mixed_tb"]],
        "cell07_mixed_br_mean": float(c07["mixed_br_mean"]),
        "cell07_mixed_br_std": float(c07["mixed_br_std"]),
        "cell07_noise_tb": [float(x) for x in c07["noise_tb"]],
        "cell07_noise_br_mean": float(c07["noise_br_mean"]),
        "cell07_noise_br_std": float(c07["noise_br_std"]),
        "cell07_noise_nz_mean": float(c07["noise_nz_mean"]),
        "cell07_noise_nz_std": float(c07["noise_nz_std"]),
        "fit_n_preds_900": int(len(fit_conf)), "fit_n_images_900": 900,
    }
    # --- evaluate on HELD-OUT test images only ---
    for key, label_name in TEST_SETS:
        s = S[key]
        tm = s["test_mask"]
        conf, y, br, nz = s["conf"][tm], s["y"][tm], s["br"][tm], s["noise"][tm]
        img_loc = s["test_local_idx"]
        n_test_img = len(SPLIT[key]["test"])
        cal = APPLY(conf, br)
        cal_mixed900 = apply_tb(conf, br, tb_mixed900, br_mean, br_std)
        cal_noise900 = apply_tb6(conf, br, nz, tb_noise900, br_mean, br_std, nz_mean, nz_std)
        cal_mixed150 = apply_tb(conf, br, [float(x) for x in c07["mixed_tb"]],
                                float(c07["mixed_br_mean"]), float(c07["mixed_br_std"]))
        cal_noise150 = apply_tb6(conf, br, nz, [float(x) for x in c07["noise_tb"]],
                                 float(c07["noise_br_mean"]), float(c07["noise_br_std"]),
                                 float(c07["noise_nz_mean"]), float(c07["noise_nz_std"]))
        cal_diag = apply_tb(conf, br, tb_diag, acdc_br_mean, acdc_br_std)
        e_raw = ece(cal["raw"], y)
        e_glob = ece(cal["T+b"], y)
        e_mixed900 = ece(cal_mixed900, y)
        e_noise900 = ece(cal_noise900, y)
        e_mixed150 = ece(cal_mixed150, y)
        e_noise150 = ece(cal_noise150, y)
        e_diag = ece(cal_diag, y)
        print(f"\n-- {det} {label_name} HELD-OUT: n_images={n_test_img}, n_preds={len(conf)} --")
        print(f"  ECE raw={e_raw:.4f} | global T+b={e_glob:.4f} | mixed-fit-900 T+b={e_mixed900:.4f} | "
              f"noise-900 T+b={e_noise900:.4f} | mixed-fit-150 T+b={e_mixed150:.4f} | "
              f"noise-150 T+b={e_noise150:.4f} | ACDC-fit T+b (DIAGNOSTIC)={e_diag:.4f}")
        for m, e in [("raw", e_raw), ("T+b-global-synth", e_glob),
                     ("T+b-mixed-fit-900", e_mixed900), ("T+b-noise-900", e_noise900),
                     ("T+b-mixed-fit-150", e_mixed150), ("T+b-noise-150", e_noise150),
                     ("T+b-ACDC-fit-DIAGNOSTIC", e_diag)]:
            result_rows.append({"detector": det, "test_set": key, "method": m,
                                "ECE": round(float(e), 4), "n_preds": int(len(conf))})
        # Bootstraps: raw vs mixed-900, raw vs noise-900, global vs mixed-900,
        # mixed-150 vs mixed-900, noise-150 vs noise-900 (diff > 0 means the
        # second method is better, so a head-to-head "better" means 900 wins).
        boot_specs = [
            (cal["raw"], "raw", cal_mixed900, "mixed-fit-900 T+b", "raw ECE - mixed-fit-900 T+b ECE"),
            (cal["raw"], "raw", cal_noise900, "noise-900 T+b", "raw ECE - noise-900 T+b ECE"),
            (cal["T+b"], "global T+b", cal_mixed900, "mixed-fit-900 T+b", "global T+b ECE - mixed-fit-900 T+b ECE"),
            (cal_mixed150, "mixed-fit-150 T+b", cal_mixed900, "mixed-fit-900 T+b", "mixed-fit-150 T+b ECE - mixed-fit-900 T+b ECE"),
            (cal_noise150, "noise-150 T+b", cal_noise900, "noise-900 T+b", "noise-150 T+b ECE - noise-900 T+b ECE"),
        ]
        for cal_a, lab_a, cal_b, lab_b, comp in boot_specs:
            md, lo, hi, v = bootstrap_diff(conf, y, img_loc, n_test_img,
                                           cal_a, cal_b, lab_a, lab_b)
            boot_rows.append({"detector": det, "test_set": key, "comparison": comp,
                              "mean_diff": round(md, 4), "ci_lo": round(lo, 4),
                              "ci_hi": round(hi, 4), "verdict": f"{lab_b} {v}"})

for key, _ in TEST_SETS:
    params_out["split"][key] = {"fit_idx": SPLIT[key]["fit"],
                                "test_idx": SPLIT[key]["test"],
                                "cell07_fit_idx": SPLIT[key]["cell07_fit"],
                                "n_fit": len(SPLIT[key]["fit"]),
                                "n_test": len(SPLIT[key]["test"])}

if len(result_rows) != 42 or len(boot_rows) != 30:
    raise SystemExit(f"STOP: expected 42 result rows + 30 bootstrap rows, "
                     f"got {len(result_rows)} + {len(boot_rows)}")

with open(os.path.join(WORK, "diag_step2b_big_fit.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["detector", "test_set", "method", "ECE", "n_preds"])
    w.writeheader()
    for r in result_rows:
        w.writerow(r)
    w.writerow({})
    w2 = csv.DictWriter(f, fieldnames=["detector", "test_set", "comparison",
                                       "mean_diff", "ci_lo", "ci_hi", "verdict"])
    w2.writeheader()
    for r in boot_rows:
        w2.writerow(r)
print("saved csv:", os.path.join(WORK, "diag_step2b_big_fit.csv"),
      f"({len(result_rows)} result rows + {len(boot_rows)} bootstrap rows)")

with open(os.path.join(WORK, "diag_step2b_params.json"), "w") as f:
    json.dump(params_out, f, indent=2)
print("saved json:", os.path.join(WORK, "diag_step2b_params.json"))

# ---- success check vs raw (from the bootstrap verdicts, not the means) ----
print("\n=== SUCCESS CHECK vs raw (WIN = CI wholly above zero; TIE = CI includes zero; LOSE = CI wholly below zero) ===")
for det in ["ft", "yolo11"]:
    for variant, comp in [("mixed-fit-900", "raw ECE - mixed-fit-900 T+b ECE"),
                          ("noise-900", "raw ECE - noise-900 T+b ECE")]:
        outs = []
        for key, _ in TEST_SETS:
            row = next(r for r in boot_rows
                       if r["detector"] == det and r["test_set"] == key and r["comparison"] == comp)
            v = row["verdict"].split()[-1]  # better / worse / none
            outs.append(f"{key}: {'WIN' if v == 'better' else ('LOSE' if v == 'worse' else 'TIE')}")
        print(f"{det} {variant} vs raw: " + " | ".join(outs))

# ---- bigger-fit check: 900-fit vs 150-fit on identical held-out test sets ----
print("\n=== BIGGER-FIT CHECK: 900-fit vs 150-fit on identical held-out test sets (diff = ECE(150) - ECE(900); 900 BETTER = CI wholly above zero) ===")
for det in ["ft", "yolo11"]:
    for variant, comp in [("mixed-fit-900", "mixed-fit-150 T+b ECE - mixed-fit-900 T+b ECE"),
                          ("noise-900", "noise-150 T+b ECE - noise-900 T+b ECE")]:
        outs = []
        for key, _ in TEST_SETS:
            row = next(r for r in boot_rows
                       if r["detector"] == det and r["test_set"] == key and r["comparison"] == comp)
            v = row["verdict"].split()[-1]  # better / worse / none
            outs.append(f"{key}: {'900 BETTER' if v == 'better' else ('900 WORSE' if v == 'worse' else 'TIE')}")
        print(f"{det} {variant} vs 150-fit: " + " | ".join(outs))

print(f"\nTotal time: {(time.time() - T0) / 60:.1f} min")
print("DONE cell-09-step2b-big-fit")
