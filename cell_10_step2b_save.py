# Sequel Step 2b cell 10 - SAVE STEP 2b (run ONCE, after cell_09 DONE)
# Uploads ALL diag_* output files from /kaggle/working as a NEW VERSION of the
# existing PRIVATE Kaggle dataset ishaqedu/sequel-diagnosis-results (created by
# cell_06, versioned by cell_08 with the Step 2 files). This is a VERSION upload,
# so `kaggle datasets create` would fail - use `kaggle datasets version` instead.
# Proven save-cell pattern: glob kaggle.json -> ~/.kaggle/kaggle.json chmod 600
# -> dataset-metadata.json -> kaggle datasets version -p <dir> -m '...' --dir-mode
# zip. Datasets are PRIVATE by default - do NOT pass -u/--public. Judge success
# by the VERSION-marker line in the CLI output, NOT by the return code.
# Expected runtime: ~2-5 min (estimate; upload of ~10-20 MB).

import os, sys, glob, json, shutil, subprocess, time

T0 = time.time()
print("Sequel Step 2b cell 10 - SAVE STEP 2b (dataset version) - starting")
WORK = "/kaggle/working"

def _ensure(import_name, pip_spec):
    try:
        __import__(import_name)
        print("have", import_name)
        return True
    except ImportError:
        print("installing", pip_spec, "...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_spec])
        __import__(import_name)
        print("installed", pip_spec)
        return True

_ensure("kaggle", "kaggle>=1.6")

# ---- collect diag outputs ----
diag_files = sorted(glob.glob(os.path.join(WORK, "diag_*")))
diag_files = [f for f in diag_files if os.path.isfile(f)]
print(f"diag files in /kaggle/working: {len(diag_files)}")
for f in diag_files:
    print(f"  {os.path.basename(f)} ({os.path.getsize(f):,} B)")
if len(diag_files) == 0:
    raise SystemExit("STOP: no diag_* files in /kaggle/working - run cells 02-05, 07 and 09 first")
EXPECTED = ["diag_exp1_deciles_ft.csv", "diag_exp1_deciles_yolo11.csv",
            "diag_exp1_terciles_ft.csv", "diag_exp1_terciles_yolo11.csv",
            "diag_overall_ece_ft.csv", "diag_overall_ece_yolo11.csv",
            "diag_matched_ft.pkl", "diag_matched_yolo11.pkl",
            "diag_params_ft.json", "diag_params_yolo11.json",
            "diag_exp1_brightness_ece_ft.png", "diag_exp1_brightness_ece_yolo11.png",
            "diag_exp2_pixel_stats.csv", "diag_exp2_glare_split.csv",
            "diag_exp2_glare_dist.png", "diag_exp4_global_vs_binned.csv",
            "diag_exp5_image_stats.csv", "diag_exp5_stat_terciles.csv",
            "diag_exp5_gap_stats.png",
            "diag_step2_mixed_fit.csv", "diag_step2_params.json",
            "diag_step2b_big_fit.csv", "diag_step2b_params.json"]
missing = [e for e in EXPECTED if not os.path.exists(os.path.join(WORK, e))]
if missing:
    print(f"WARNING: expected files missing ({len(missing)}): {missing}")
    print("Continuing with what exists - but note the gaps in the runbook before calling this DONE.")
else:
    print(f"All {len(EXPECTED)} expected diag files present.")

# ---- kaggle.json setup (contents NEVER printed) ----
hits = glob.glob("/kaggle/input/**/kaggle.json", recursive=True)
if not hits:
    raise SystemExit("STOP: kaggle.json not found under /kaggle/input - is kaggle-credentials attached?")
os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
shutil.copy(hits[0], os.path.expanduser("~/.kaggle/kaggle.json"))
os.chmod(os.path.expanduser("~/.kaggle/kaggle.json"), 0o600)
print("kaggle.json copied to ~/.kaggle/kaggle.json (chmod 600) - contents NOT printed")

# ---- staging dir + metadata (rebuilt fresh so the version holds exactly the current diag files) ----
SAVE_DIR = os.path.join(WORK, "sequel-diagnosis-results")
if os.path.isdir(SAVE_DIR):
    shutil.rmtree(SAVE_DIR)
os.makedirs(SAVE_DIR, exist_ok=True)
for f in diag_files:
    shutil.copy(f, os.path.join(SAVE_DIR, os.path.basename(f)))
meta = {
    "title": "Sequel Diagnosis Results",
    "id": "ishaqedu/sequel-diagnosis-results",
    "licenses": [{"name": "CC0-1.0"}],
    "description": ("Diagnosis for the sequel paper 'Closing the Real-Night Gap' "
                    "(parent: T-ITS-26-12-6913): brightness-vs-ECE bins, glare confounders, "
                    "global vs per-tercile T+b, and synth-night gap stats for FT YOLOv10m "
                    "and YOLO11 on BDD100K, ACDC and ExDark. "
                    "Step 2: mixed real-night fit (150 images each from ACDC, ExDark, BDD "
                    "Night+Rain) + noise-conditioned T+b, evaluated on held-out images. "
                    "Step 2b: larger mixed fit (300 images each, 900 total, superset of the "
                    "Step 2 fit) + noise, with the 900-vs-150 head-to-head on identical "
                    "held-out images."),
}
with open(os.path.join(SAVE_DIR, "dataset-metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("staging dir:", SAVE_DIR, f"({len(os.listdir(SAVE_DIR))} files incl. dataset-metadata.json)")
print("metadata title:", meta["title"], "| id:", meta["id"])

# ---- create a NEW VERSION of the existing dataset ----
# NOTE: use the `kaggle` console binary, NOT `python -m kaggle` (kaggle 2.0.2 has
# no __main__: "No module named kaggle.__main__; 'kaggle' is a package and cannot
# be directly executed"). `datasets create` would fail here because the dataset
# already exists - `datasets version` is the correct call.
kaggle_bin = shutil.which("kaggle")
if not kaggle_bin:
    print("ERROR: `kaggle` console binary not found on PATH - dataset version NOT created")
    print("STOP: fix PATH or install kaggle, then re-run this cell ONLY.")
else:
    r = subprocess.run([kaggle_bin, "datasets", "version",
                        "-p", SAVE_DIR,
                        "-m", "Step 2b: larger mixed fit (300/set) + noise results",
                        "--dir-mode", "zip"],
                       capture_output=True, text=True, timeout=1800)
    print("--- kaggle CLI stdout ---")
    print(r.stdout)
    print("--- kaggle CLI stderr (tail) ---")
    print((r.stderr or "")[-1000:])
    print("return code:", r.returncode)
    out = (r.stdout or "").lower()
    combined = out + (r.stderr or "").lower()
    if "created" in out or ("version" in out and "sequel-diagnosis-results" in out):
        print("VERSION-MARKER: dataset ishaqedu/sequel-diagnosis-results new version created (see CLI output above)")
    elif any(s in combined for s in ("already exists", "already exist", "no changes", "nothing to upload", "identical")):
        print("NOTE: no new version was created - the CLI reports this version's content "
              "already exists (or nothing changed). Check the dataset page to confirm "
              "which version is current; do NOT re-run blindly.")
    else:
        print("WARNING: no version-marker line in CLI output - check the output above; "
              "the version may not have been created.")

print(f"\nTotal time: {(time.time() - T0) / 60:.1f} min")
print("DONE cell-10-save-step2b")
