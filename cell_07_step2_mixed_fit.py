# Sequel Step 2 cell 07 - mixed real-night fit + noise-conditioned T+b (run ONCE)
# Question: does fitting T+b on a SMALL MIXED real-night sample (150 images each
# from ACDC, ExDark, BDD Night+Rain) beat raw on ALL THREE held-out test sets -
# and does conditioning on dark-region noise (lap_dark_std) help further?
# Variants (per detector, fitted separately): (1) raw; (2) T+b-global-synth (v5
# params, baseline); (3) T+b-mixed-fit (standard brightness-only T+b fitted on
# the 450-image mixed fit subset); (4) T+b-noise (logT/b depend on brightness z
# AND lap_dark_std z, 6 params); (5) T+b-ACDC-fit-DIAGNOSTIC (refit exactly as
# in Exp 3 on ALL ACDC images - IN-SAMPLE for ACDC, reference ONLY, never a
# method; only its ExDark/BDD transfer columns are informative).
# CRITICAL VALIDITY RULE: the fit set (150/set) is DISJOINT from the test set.
# Evaluation is ONLY on held-out images. The cell asserts disjointness and sizes.
# Data join: lap_dark_std per image comes from diag_exp5_image_stats.csv, joined
# to the matched pickles via the YOLO11 pred pickles' basenames (same expression
# cell_05 used to write the CSV). Join verified by hard STOPs (see below).
# The 5 ExDark images with NaN lap_dark_std are EXCLUDED from the entire Step 2
# (fit pool + test, all variants) so every method is judged on identical sets.
# Bootstrap (1000 resamples, seed 1, over held-out test images): raw vs
# mixed-fit, raw vs noise-variant, global vs mixed-fit. Verdicts from CIs.
# Success criterion (plan): win or tie raw ECE on ALL THREE test sets.
# Loads diag_matched_{ft,yolo11}.pkl + diag_exp5_image_stats.csv + YOLO11 pred
# pickles from /kaggle/working (no re-matching, no images needed).
# Saves: diag_step2_mixed_fit.csv, diag_step2_params.json.
# Expected runtime: ~5-10 min (estimate; 3 fits x 2 detectors + 18 bootstraps).

import os, sys, glob, json, pickle, re, math, subprocess, time
import collections

T0 = time.time()
print("Sequel Step 2 cell 07 - mixed real-night fit + noise-conditioned T+b - starting")
WORK = "/kaggle/working"
N_BINS = 15
N_BOOT = 1000
BOOT_SEED = 1
SPLIT_SEED = 1
N_FIT_PER_SET = 150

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

def make_split(n_images, n_fit, excluded, seed):
    """Random fit/test split of image indices 0..n_images-1, excluding `excluded`
    indices from the pool entirely. Returns (fit_idx, test_idx) as sorted lists
    of Python ints. Deterministic for a fixed seed. Asserts sizes + disjointness."""
    excl = set(int(x) for x in excluded)
    pool = [i for i in range(n_images) if i not in excl]
    if len(pool) < n_fit:
        raise SystemExit(f"STOP: pool {len(pool)} < n_fit {n_fit}")
    rng = np.random.default_rng(seed)
    perm = [int(x) for x in rng.permutation(pool)]
    fit_idx = sorted(perm[:n_fit])
    test_idx = sorted(perm[n_fit:])
    assert len(fit_idx) == n_fit and len(test_idx) == len(pool) - n_fit
    assert len(set(fit_idx) & set(test_idx)) == 0
    assert sorted(fit_idx + test_idx) == sorted(pool)
    return fit_idx, test_idx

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

# ---- NaN lap_dark_std: exclude those images from the ENTIRE Step 2 ----
NAN_IDX = {}
NAN_BASES = {}
for key, _ in TEST_SETS:
    nz = NOISE_BY_SET[key]
    idx = [int(i) for i in np.where(np.isnan(nz))[0]]
    NAN_IDX[key] = idx
    NAN_BASES[key] = [BASES_BY_SET[key][i] for i in idx]
    print(f"NaN lap_dark_std in {key}: {len(idx)} images (excluded from fit pool + test)")
print(f"excluded NaN basenames: {NAN_BASES}")

# ---- fit/test split: 150 images per set, seed 1, disjoint by construction ----
SPLIT = {}
for key, _ in TEST_SETS:
    n_img = M_FT["sets"][key]["n_images"]
    if M_Y11["sets"][key]["n_images"] != n_img:
        raise SystemExit(f"STOP: n_images mismatch FT vs YOLO11 for {key}")
    fit_idx, test_idx = make_split(n_img, N_FIT_PER_SET, NAN_IDX[key], SPLIT_SEED)
    SPLIT[key] = {"fit": fit_idx, "test": test_idx}
    ib = M_FT["sets"][key]["img_bright"]
    print(f"split {key}: n_images={n_img}, fit={len(fit_idx)}, test={len(test_idx)} "
          f"(excluded NaN: {len(NAN_IDX[key])}); "
          f"mean bright fit={float(np.mean(ib[fit_idx])):.2f}, "
          f"test={float(np.mean(ib[test_idx])):.2f}")

import csv
result_rows = []   # (detector, test_set, method, ECE, n_preds)
boot_rows = []     # (detector, test_set, comparison, mean_diff, ci_lo, ci_hi, verdict)
params_out = {"split_seed": SPLIT_SEED, "n_fit_per_set": N_FIT_PER_SET,
              "excluded_nan_basenames": NAN_BASES, "split": {}, "detectors": {}}

for det, M in [("ft", M_FT), ("yolo11", M_Y11)]:
    print(f"\n############ STEP 2 - {det} ############")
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
    # --- pooled fit subset (all 3 sets) ---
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
    # --- (3) mixed-fit T+b (brightness-only) ---
    tb_mixed = fit_tb(fit_conf, fit_y, fit_br, br_mean, br_std, "mixed real-night fit")
    # --- (4) noise-conditioned T+b (6 params) ---
    tb_noise = fit_tb6(fit_conf, fit_y, fit_br, fit_nz,
                       br_mean, br_std, nz_mean, nz_std, "mixed real-night fit + noise")
    # --- (5) DIAGNOSTIC ONLY: refit T+b on ALL ACDC images, exactly as in Exp 3 ---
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
    params_out["detectors"][det] = {
        "mixed_tb": tb_mixed, "mixed_br_mean": br_mean, "mixed_br_std": br_std,
        "noise_tb": tb_noise, "noise_br_mean": br_mean, "noise_br_std": br_std,
        "noise_nz_mean": nz_mean, "noise_nz_std": nz_std,
        "diag_tb": tb_diag, "diag_br_mean": acdc_br_mean, "diag_br_std": acdc_br_std,
        "fit_n_preds": int(len(fit_conf)), "fit_n_images": 450,
    }
    # --- evaluate on HELD-OUT test images only ---
    for key, label_name in TEST_SETS:
        s = S[key]
        tm = s["test_mask"]
        conf, y, br, nz = s["conf"][tm], s["y"][tm], s["br"][tm], s["noise"][tm]
        img_loc = s["test_local_idx"]
        n_test_img = len(SPLIT[key]["test"])
        cal = APPLY(conf, br)
        cal_mixed = apply_tb(conf, br, tb_mixed, br_mean, br_std)
        cal_noise = apply_tb6(conf, br, nz, tb_noise, br_mean, br_std, nz_mean, nz_std)
        cal_diag = apply_tb(conf, br, tb_diag, acdc_br_mean, acdc_br_std)
        e_raw = ece(cal["raw"], y)
        e_glob = ece(cal["T+b"], y)
        e_mixed = ece(cal_mixed, y)
        e_noise = ece(cal_noise, y)
        e_diag = ece(cal_diag, y)
        print(f"\n-- {det} {label_name} HELD-OUT: n_images={n_test_img}, n_preds={len(conf)} --")
        print(f"  ECE raw={e_raw:.4f} | global T+b={e_glob:.4f} | mixed-fit T+b={e_mixed:.4f} | "
              f"noise T+b={e_noise:.4f} | ACDC-fit T+b (DIAGNOSTIC)={e_diag:.4f}")
        for m, e in [("raw", e_raw), ("T+b-global-synth", e_glob),
                     ("T+b-mixed-fit", e_mixed), ("T+b-noise", e_noise),
                     ("T+b-ACDC-fit-DIAGNOSTIC", e_diag)]:
            result_rows.append({"detector": det, "test_set": key, "method": m,
                                "ECE": round(float(e), 4), "n_preds": int(len(conf))})
        # Bootstraps: raw vs mixed-fit, raw vs noise, global vs mixed-fit.
        for cal_b, lab_b, comp in [
                (cal_mixed, "mixed-fit T+b", "raw ECE - mixed-fit T+b ECE"),
                (cal_noise, "noise T+b", "raw ECE - noise T+b ECE"),
                (cal_mixed, "mixed-fit T+b", "global T+b ECE - mixed-fit T+b ECE")]:
            cal_a = cal["raw"] if comp.startswith("raw") else cal["T+b"]
            lab_a = "raw" if comp.startswith("raw") else "global T+b"
            md, lo, hi, v = bootstrap_diff(conf, y, img_loc, n_test_img,
                                           cal_a, cal_b, lab_a, lab_b)
            boot_rows.append({"detector": det, "test_set": key, "comparison": comp,
                              "mean_diff": round(md, 4), "ci_lo": round(lo, 4),
                              "ci_hi": round(hi, 4), "verdict": f"{lab_b} {v}"})

for key, _ in TEST_SETS:
    params_out["split"][key] = {"fit_idx": SPLIT[key]["fit"],
                                "test_idx": SPLIT[key]["test"],
                                "n_fit": len(SPLIT[key]["fit"]),
                                "n_test": len(SPLIT[key]["test"])}

with open(os.path.join(WORK, "diag_step2_mixed_fit.csv"), "w", newline="") as f:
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
print("saved csv:", os.path.join(WORK, "diag_step2_mixed_fit.csv"),
      f"({len(result_rows)} result rows + {len(boot_rows)} bootstrap rows)")

with open(os.path.join(WORK, "diag_step2_params.json"), "w") as f:
    json.dump(params_out, f, indent=2)
print("saved json:", os.path.join(WORK, "diag_step2_params.json"))

# ---- success check vs raw (from the bootstrap verdicts, not the means) ----
print("\n=== SUCCESS CHECK vs raw (WIN = CI wholly above zero; TIE = CI includes zero; LOSE = CI wholly below zero) ===")
for det in ["ft", "yolo11"]:
    for variant, comp in [("mixed-fit", "raw ECE - mixed-fit T+b ECE"),
                          ("noise", "raw ECE - noise T+b ECE")]:
        outs = []
        for key, _ in TEST_SETS:
            row = next(r for r in boot_rows
                       if r["detector"] == det and r["test_set"] == key and r["comparison"] == comp)
            v = row["verdict"].split()[-1]  # better / worse / none
            outs.append(f"{key}: {'WIN' if v == 'better' else ('LOSE' if v == 'worse' else 'TIE')}")
        print(f"{det} {variant} vs raw: " + " | ".join(outs))

print(f"\nTotal time: {(time.time() - T0) / 60:.1f} min")
print("DONE cell-07-step2-mixed-fit")
