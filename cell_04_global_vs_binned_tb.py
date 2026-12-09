# Sequel diagnosis cell 04 - EXP 3: global T+b vs per-tercile (binned) T+b (run FOURTH, one time)
# Question: does real night vary too much within one dataset for ONE global temperature?
# (a) Fit T+b separately per brightness tercile (3 local fits on synth train, same
#     fitting code as the parent) vs the one global T+b fit; compare ECE on
#     ACDC / ExDark / BDD 10k. Each test image uses the local fit of ITS tercile
#     (tercile cuts from cell 02, synth-train image brightness).
# (b) DIAGNOSTIC ONLY (labelled in every print + in the CSV): fit T+b ON ACDC val
#     itself and test on ExDark. This is IN-SAMPLE for ACDC (it cannot lose there),
#     so it only answers "how much would real-night fitting help transfer?" - it is
#     NOT a method and must never be reported as one.
# Bootstrap (1000 resamples, seed 1): paired CIs for (global T+b ECE - binned T+b ECE)
# and for (global T+b ECE - ACDC-fit T+b ECE) on ExDark. diff > 0 means the second
# method is better; verdict read from the CI, not the mean.
# Loads diag_matched_{ft,yolo11}.pkl from cell 02 (no re-matching, no images needed).
# Saves: diag_exp4_global_vs_binned.csv.
# Expected runtime: ~5-10 min (estimate; fits are fast, bootstrap dominates).

import os, sys, glob, json, pickle, re, math, subprocess, time
import collections

T0 = time.time()
print("Sequel diagnosis cell 04 - EXP 3 global vs binned T+b - starting")
WORK = "/kaggle/working"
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

# ---- T+b fitting (SAME objective as parent: sum NLL + 1.0*(a1^2+c1^2) + 0.01*(a0^2+c0^2)) ----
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

def bootstrap_diff(conf, y, img_idx, n_img, cal_a, cal_b, label_a, label_b):
    """Paired bootstrap of (ECE_a - ECE_b) over images. diff > 0 means B is better."""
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

import csv
TEST_SETS = [("bdd10k", "BDD 10k Night+Rain"), ("acdc", "ACDC val"), ("exdark", "ExDark")]
TERC_NAMES = ["dark", "mid", "bright"]
result_rows = []   # (detector, test_set, method, ECE, n_preds)
boot_rows = []     # (detector, test_set, comparison, mean_diff, ci_lo, ci_hi, verdict)

for det, M in [("ft", M_FT), ("yolo11", M_Y11)]:
    print(f"\n############ EXP 3 - {det} ############")
    APPLY = make_apply(M["params"])
    P = M["params"]
    terc_cuts = np.array(M["terc_cuts"])
    # --- (a) per-tercile local fits on synth train ---
    S_syn = M["sets"]["synth"]
    conf_s, y_s, br_s = S_syn["conf"], S_syn["label"], S_syn["bright"]
    ib_syn = S_syn["img_bright"]
    terc_syn = np.clip(np.digitize(ib_syn, terc_cuts), 0, 2)
    print(f"{det} local T+b fits on synth train (tercile cuts {terc_cuts[0]:.2f} / {terc_cuts[1]:.2f}):")
    local_tb = []
    for ti in range(3):
        pmask = terc_syn[S_syn["img_idx"]] == ti
        tb = fit_tb(conf_s[pmask], y_s[pmask], br_s[pmask],
                    P["br_mean"], P["br_std"], f"synth tercile {TERC_NAMES[ti]}")
        local_tb.append(tb)
    # --- (b) DIAGNOSTIC ONLY: fit T+b on ACDC val itself ---
    S_acdc = M["sets"]["acdc"]
    acdc_br_mean = float(np.mean(S_acdc["img_bright"]))
    acdc_br_std = float(np.std(S_acdc["img_bright"])) or 1.0
    print(f"{det} DIAGNOSTIC-ONLY fit: T+b fitted ON ACDC val itself "
          f"(in-sample; z from ACDC mean {acdc_br_mean:.2f} / std {acdc_br_std:.2f}).")
    print("  This is NOT a method - it only measures how much real-night fitting would help transfer.")
    tb_acdc = fit_tb(S_acdc["conf"], S_acdc["label"], S_acdc["bright"],
                     acdc_br_mean, acdc_br_std, "ACDC val (DIAGNOSTIC)")
    # --- evaluate on the 3 test sets ---
    for key, label_name in TEST_SETS:
        S = M["sets"][key]
        conf, y, br = S["conf"], S["label"], S["bright"]
        img_idx, ib = S["img_idx"], S["img_bright"]
        cal = APPLY(conf, br)
        # Binned T+b: each image uses its tercile's local fit.
        terc_img = np.clip(np.digitize(ib, terc_cuts), 0, 2)
        cal_binned = np.empty_like(conf)
        for ti in range(3):
            pmask = terc_img[img_idx] == ti
            cal_binned[pmask] = apply_tb(conf[pmask], br[pmask], local_tb[ti],
                                         P["br_mean"], P["br_std"])
        # ACDC-fit T+b (diagnostic), applied with ACDC standardisation.
        cal_acdcfit = apply_tb(conf, br, tb_acdc, acdc_br_mean, acdc_br_std)
        e_raw = ece(cal["raw"], y)
        e_platt = ece(cal["platt-day"], y)
        e_iso = ece(cal["isotonic-day"], y)
        e_glob = ece(cal["T+b"], y)
        e_bin = ece(cal_binned, y)
        e_acdcfit = ece(cal_acdcfit, y)
        print(f"\n-- {det} {label_name}: n={len(conf)} preds --")
        print(f"  ECE raw={e_raw:.4f} | platt-day={e_platt:.4f} | iso-day={e_iso:.4f} | "
              f"global T+b={e_glob:.4f} | BINNED T+b={e_bin:.4f} | "
              f"ACDC-fit T+b (DIAGNOSTIC)={e_acdcfit:.4f}")
        for m, e in [("raw", e_raw), ("platt-day", e_platt), ("isotonic-day", e_iso),
                     ("T+b-global", e_glob), ("T+b-binned", e_bin),
                     ("T+b-ACDC-fit-DIAGNOSTIC", e_acdcfit)]:
            result_rows.append({"detector": det, "test_set": key, "method": m,
                                "ECE": round(float(e), 4), "n_preds": int(len(conf))})
        # Bootstrap: global vs binned (all 3 sets).
        md, lo, hi, v = bootstrap_diff(conf, y, img_idx, S["n_images"],
                                       cal["T+b"], cal_binned, "global T+b", "binned T+b")
        boot_rows.append({"detector": det, "test_set": key,
                          "comparison": "global T+b ECE - binned T+b ECE",
                          "mean_diff": round(md, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                          "verdict": f"binned T+b {v}"})
        # Bootstrap: global vs ACDC-fit on ExDark only (the transfer question).
        if key == "exdark":
            md2, lo2, hi2, v2 = bootstrap_diff(conf, y, img_idx, S["n_images"],
                                               cal["T+b"], cal_acdcfit,
                                               "global T+b", "ACDC-fit T+b (DIAGNOSTIC)")
            boot_rows.append({"detector": det, "test_set": key,
                              "comparison": "global T+b ECE - ACDC-fit T+b ECE (DIAGNOSTIC)",
                              "mean_diff": round(md2, 4), "ci_lo": round(lo2, 4),
                              "ci_hi": round(hi2, 4),
                              "verdict": f"ACDC-fit T+b (DIAGNOSTIC) {v2}"})

with open(os.path.join(WORK, "diag_exp4_global_vs_binned.csv"), "w", newline="") as f:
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
print("saved csv:", os.path.join(WORK, "diag_exp4_global_vs_binned.csv"))

print(f"\nTotal time: {(time.time() - T0) / 60:.1f} min")
print("DONE cell-04-exp3-global-vs-binned-tb")
