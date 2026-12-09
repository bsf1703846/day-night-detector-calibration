# Sequel diagnosis cell 06 - SAVE (run LAST, one time, after cells 01-05 all DONE)
# Saves every diag_* output file from /kaggle/working into the new PRIVATE Kaggle
# dataset ishaqedu/sequel-diagnosis-results (proven save-cell pattern: glob kaggle.json
# -> ~/.kaggle/kaggle.json chmod 600 -> dataset-metadata.json -> kaggle datasets
# create -p <dir> --dir-mode zip). Datasets are PRIVATE by default - do NOT pass
# -u/--public. Judge success by the CREATED-marker line in the CLI output,
# NOT by the return code.
# Expected runtime: ~2-5 min (estimate; upload of ~10-20 MB).

import os, sys, glob, json, shutil, subprocess, time

T0 = time.time()
print("Sequel diagnosis cell 06 - SAVE - starting")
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
    raise SystemExit("STOP: no diag_* files in /kaggle/working - run cells 02-05 first")
EXPECTED = ["diag_exp1_deciles_ft.csv", "diag_exp1_deciles_yolo11.csv",
            "diag_exp1_terciles_ft.csv", "diag_exp1_terciles_yolo11.csv",
            "diag_overall_ece_ft.csv", "diag_overall_ece_yolo11.csv",
            "diag_matched_ft.pkl", "diag_matched_yolo11.pkl",
            "diag_params_ft.json", "diag_params_yolo11.json",
            "diag_exp1_brightness_ece_ft.png", "diag_exp1_brightness_ece_yolo11.png",
            "diag_exp2_pixel_stats.csv", "diag_exp2_glare_split.csv",
            "diag_exp2_glare_dist.png", "diag_exp4_global_vs_binned.csv",
            "diag_exp5_image_stats.csv", "diag_exp5_stat_terciles.csv",
            "diag_exp5_gap_stats.png"]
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

# ---- staging dir + metadata ----
SAVE_DIR = os.path.join(WORK, "sequel-diagnosis-results")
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
                    "and YOLO11 on BDD100K, ACDC and ExDark."),
}
with open(os.path.join(SAVE_DIR, "dataset-metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("staging dir:", SAVE_DIR, f"({len(os.listdir(SAVE_DIR))} files incl. dataset-metadata.json)")
print("metadata title:", meta["title"], "| id:", meta["id"])

# ---- create the dataset ----
# NOTE: use the `kaggle` console binary, NOT `python -m kaggle` (kaggle 2.0.2 has
# no __main__: "No module named kaggle.__main__; 'kaggle' is a package and cannot
# be directly executed").
kaggle_bin = shutil.which("kaggle")
if not kaggle_bin:
    print("ERROR: `kaggle` console binary not found on PATH - dataset NOT created")
    print("STOP: fix PATH or install kaggle, then re-run this cell ONLY.")
else:
    r = subprocess.run([kaggle_bin, "datasets", "create",
                        "-p", SAVE_DIR, "--dir-mode", "zip"],
                       capture_output=True, text=True, timeout=1800)
    print("--- kaggle CLI stdout ---")
    print(r.stdout)
    print("--- kaggle CLI stderr (tail) ---")
    print((r.stderr or "")[-1000:])
    print("return code:", r.returncode)
    created = ("created" in (r.stdout or "").lower()) or ("sequel-diagnosis-results" in (r.stdout or ""))
    if created:
        print("CREATED-MARKER: dataset ishaqedu/sequel-diagnosis-results created (see CLI output above)")
    else:
        print("WARNING: no created-marker line in CLI output - check the output above; "
              "the dataset may already exist (use `kaggle datasets version -p <dir> -m '...'` "
              "to add a new version instead of re-creating).")

print(f"\nTotal time: {(time.time() - T0) / 60:.1f} min")
print("DONE cell-06-save")
