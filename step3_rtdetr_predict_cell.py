# Step 3 detectors: RT-DETR-L (COCO weights) predictions on all sets
# RT-DETR-L is COCO-pretrained (NOT day-fine-tuned like best_day_only.pt).
# Its predictions carry COCO class ids, converted here to BDD ids:
# COCO->BDD {1:0 bicycle, 5:1 bus, 2:2 car, 3:3 motorcycle, 0:4 person, 9:6 traffic light, 7:9 truck}
# Classes outside the 7 kept are dropped at storage; counts printed.
# Sets: day-strict train (346), synth night v2 (976), 10k Night+Rain (4381), ACDC val (406), ExDark (7344)
# Total 13,453 images. Each set saved to its own pickle (reuse-if-complete).
# Self-contained cell. No calibration here - that is the next cell (step3-calib-rtdetr).
# LESSONS from the YOLO11 saga (4 failed attempts, 5 Dec 2026):
# - Do NOT pin ultralytics (ultralytics==8.3.0 forced numpy down to 1.26.4, which is
#   binary-incompatible with this Python 3.13 image). Install the LATEST ultralytics
#   in the cell itself ("numpy>=2.1" first, then ultralytics) - the cloud session
#   does NOT have ultralytics preinstalled (FIX 4 lesson, 5 Dec 2026).
# - OOM lesson (FIX 5, 5 Dec 2026): set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
#   before importing torch, use CHUNK 50 (not 200), empty_cache + gc after each chunk.
# - The weights must match the installed ultralytics, so download the LATEST
#   rtdetr-l.pt (HF main branch, built for current ultralytics), NOT an old release file.
# - The weights download + model load happen EARLY (fail-fast in ~5 min instead of
#   after the ~35 min ExDark download).
# - A KERNEL RESTART is required before running this cell IF a previous cell in this
#   session imported a broken numpy / ultralytics. If this session already ran the
#   YOLO11 FIX 3 cell successfully, no restart is needed - same session, same env.
# - Do NOT re-run any other cell. Paste into a NEW cell at the bottom and run ONLY it.
# - Do NOT refresh while a cell runs (notebook header may show "Failed to save draft").
# Expect ~60 min total if the load succeeds.
!pip install -q "numpy>=2.1" huggingface_hub ultralytics
import os, glob, json, pickle, gc, time, shutil, sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np
import torch
import cv2
if not getattr(torch, "_fixed", False):
    _orig = torch.load
    def _safe_load(*a, **k):
        k["weights_only"] = False
        return _orig(*a, **k)
    torch.load = _safe_load
    torch._fixed = True

import ultralytics
print("Python:", sys.version.split()[0])
print("numpy:", np.__version__)
print("ultralytics:", ultralytics.__version__)
rng_test = np.random.default_rng(1)
print("numpy.random OK, sample:", float(rng_test.uniform(0, 1)))

T0 = time.time()
COCO2BDD = {1: 0, 5: 1, 2: 2, 3: 3, 0: 4, 9: 6, 7: 9}  # COCO id -> BDD id
KEEP_BDD = {0, 1, 2, 3, 4, 6, 9}
OLD_VAL = "/kaggle/input/datasets/aayusmaanjain/bdd100k-for-self-driving-cars/Data/val"
WORK = "/kaggle/working"

# --- PREAMBLE 1: restore pickles from the attached step2-pickles dataset ---
def restore_pickle(name, ds):
    dst = os.path.join(WORK, name)
    if os.path.exists(dst):
        print(f"{name} already in /kaggle/working")
        return
    cands = [os.path.join("/kaggle/input/datasets/ishaqedu", ds, name)]
    cands += glob.glob(f"/kaggle/input/**/{ds}/{name}", recursive=True)
    src = next((c for c in cands if os.path.exists(c)), None)
    if src is None:
        raise SystemExit(f"{name} NOT FOUND (neither /kaggle/working nor the {ds} dataset - is it attached?). STOPPING.")
    shutil.copy(src, dst)
    print(f"{name} restored from {ds}: {os.path.getsize(dst)} bytes")

restore_pickle("dayonly_preds.pkl", "step2-pickles")
restore_pickle("synth_preds_v2.pkl", "step2-pickles")

with open(os.path.join(WORK, "dayonly_preds.pkl"), "rb") as f:
    data = pickle.load(f)
groups_old = data["groups"]
day_strict = sorted(groups_old["day_strict"])
day_all = sorted(groups_old["day"])
print(f"day-strict: {len(day_strict)} (expect 346), day: {len(day_all)} (expect 976)")

# --- WEIGHTS + MODEL LOAD (fail-fast, BEFORE the long ExDark download) ---
import urllib.request
W = "/kaggle/working/rtdetr-l.pt"
if not os.path.exists(W):
    URLS = [
        "https://huggingface.co/Ultralytics/RT-DETR/resolve/main/rtdetr-l.pt",
        "https://github.com/ultralytics/assets/releases/latest/download/rtdetr-l.pt",
    ]
    ok = False
    for u in URLS:
        try:
            print("Downloading rtdetr-l.pt from:", u)
            urllib.request.urlretrieve(u, W)
            if os.path.getsize(W) > 10_000_000:
                ok = True
                break
            print("download too small, trying next URL")
        except Exception as e:
            print("download failed from", u, ":", e)
    if not ok:
        raise SystemExit("rtdetr-l.pt download FAILED from both URLs - STOPPING.")
    print("rtdetr-l.pt downloaded:", f"{os.path.getsize(W)/1024/1024:.1f} MB")
else:
    print("rtdetr-l.pt already present:", f"{os.path.getsize(W)/1024/1024:.1f} MB")

from ultralytics import YOLO
try:
    model = YOLO(W)
    print("RT-DETR-L loaded (COCO weights)")
except Exception as e:
    print("RT-DETR-L LOAD FAILED - ultralytics", ultralytics.__version__, "numpy", np.__version__)
    print("Error:", type(e).__name__, e)
    raise

# --- PREAMBLE 2: regenerate synth_night_v2 images if missing (EXACT v2 code, seed 1) ---
def img_stats(gray):
    b = float(gray.mean()) / 255.0
    c = float(gray.std()) / 255.0
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    n = float((gray.astype(np.float32) - blur.astype(np.float32)).std()) / 255.0
    return [b, c, n]

SYNTH_DIR = os.path.join(WORK, "synth_night_v2")
existing = glob.glob(os.path.join(SYNTH_DIR, "*.jpg"))
if len(existing) == 976:
    print(f"synth_night_v2 already present: {len(existing)} images")
else:
    print(f"synth_night_v2 has {len(existing)}/976 images - regenerating (seed 1, v2 params)...")
    os.makedirs(SYNTH_DIR, exist_ok=True)
    rng = np.random.default_rng(1)

    def add_glare(f, rng):
        H, W = f.shape[:2]
        n = int(rng.integers(3, 9))
        for _ in range(n):
            amp = float(rng.uniform(60, 150))
            sig = float(rng.uniform(8, 30))
            cx = int(rng.integers(0, W)); cy = int(rng.integers(0, H))
            r = int(3 * sig)
            x0, x1 = max(0, cx - r), min(W, cx + r + 1)
            y0, y1 = max(0, cy - r), min(H, cy + r + 1)
            xs = np.arange(x0, x1)[None, :] - cx
            ys = np.arange(y0, y1)[:, None] - cy
            g = amp * np.exp(-(xs ** 2 + ys ** 2) / (2 * sig ** 2))
            f[y0:y1, x0:x1] += g[:, :, None]
        return f

    synth_stats = {}
    for p in day_all:
        stem = os.path.splitext(os.path.basename(p))[0]
        out = os.path.join(SYNTH_DIR, stem + ".jpg")
        gamma = float(rng.uniform(0.9, 2.2))
        scale = float(rng.uniform(0.5, 1.0))
        sigma = float(rng.uniform(5, 15))
        img = cv2.imread(p)
        f = img.astype(np.float32) / 255.0 * scale
        f = np.power(np.clip(f, 0, 1), gamma)
        f = f * 255.0
        f = add_glare(f, rng)
        noise = rng.normal(0, sigma, f.shape).astype(np.float32)
        f = np.clip(f + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(out, f)
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        synth_stats[stem] = img_stats(gray)
    print(f"Synthetic night v2 regenerated: {len(glob.glob(os.path.join(SYNTH_DIR, '*.jpg')))} images")
    sb = [v[0] for v in synth_stats.values()]; sc = [v[1] for v in synth_stats.values()]
    print(f"Synth v2 stats check: brightness {min(sb):.3f}-{max(sb):.3f}, contrast {min(sc):.3f}-{max(sc):.3f} (expect 0.019-0.590, 0.037-0.319)")

synth_imgs = [os.path.join(SYNTH_DIR, os.path.splitext(os.path.basename(p))[0] + ".jpg") for p in day_all]
print(f"synth: {len(synth_imgs)} (expect 976)")

# --- PREAMBLE 3: re-download ExDark images if missing ---
EX_ROOT = os.path.join(WORK, "exdark", "data")
ex_count = len(glob.glob(os.path.join(EX_ROOT, "**", "*.jpg"), recursive=True))
if ex_count >= 7344:
    print(f"ExDark images already present: {ex_count}")
else:
    print(f"ExDark images present: {ex_count}/7344 - re-downloading from HuggingFace (dronefreak/ExDark, data/**; unauthenticated, expect 429 waits, library auto-retries)...")
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id="dronefreak/ExDark", repo_type="dataset", allow_patterns=["data/**"], local_dir=os.path.join(WORK, "exdark"))
    ex_count = len(glob.glob(os.path.join(EX_ROOT, "**", "*.jpg"), recursive=True))
    print(f"ExDark images after download: {ex_count} (expect 7344)")
    if ex_count < 7344:
        raise SystemExit("ExDark download incomplete - STOPPING.")

# --- 10k Night+Rain (groups from the raw label JSONs' attributes, same as the 10k run) ---
def find_val10k():
    for base in ["/kaggle/working/val10k", "/kaggle/input/datasets/ishaqedu/bdd100k-val10k"]:
        if os.path.isdir(os.path.join(base, "labels_yolo")) and os.path.isdir(os.path.join(base, "data", "images_100k", "100k", "val")):
            return base
    return None
V10K = find_val10k()
if V10K is None:
    raise SystemExit("val10k NOT FOUND. STOPPING.")
IMG_DIR = os.path.join(V10K, "data", "images_100k", "100k", "val")
LBL_DIR = os.path.join(V10K, "data", "labels", "100k", "val")
val_imgs = sorted(glob.glob(os.path.join(IMG_DIR, "**", "*.jpg"), recursive=True))
img_by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in val_imgs}
groups10k = {"day": [], "day_strict": [], "night": [], "rain": [], "other": []}
for jf in sorted(glob.glob(os.path.join(LBL_DIR, "**", "*.json"), recursive=True)):
    d = json.load(open(jf))
    stem = os.path.splitext(d["name"])[0]
    p = img_by_stem.get(stem)
    if p is None:
        continue
    a = d.get("attributes", {}) or {}
    tod = str(a.get("timeofday", "")).lower()
    w = str(a.get("weather", "")).lower()
    if w == "rainy":
        groups10k["rain"].append(p)
    elif tod == "night":
        groups10k["night"].append(p)
    elif tod == "daytime":
        groups10k["day"].append(p)
        if w == "clear":
            groups10k["day_strict"].append(p)
    else:
        groups10k["other"].append(p)
test10k = sorted(set(groups10k["night"]) | set(groups10k["rain"]))
print(f"10k Night+Rain test: {len(test10k)} (expect 4381)")

# --- ACDC val images ---
roots = glob.glob('/kaggle/input/**/rgb_anon_trainvaltest', recursive=True)
if not roots:
    raise SystemExit('rgb_anon_trainvaltest NOT FOUND - STOPPING.')
IMG_ROOT = roots[0]
CONDS = ['night', 'rain', 'fog', 'snow']
acdc_imgs = []
for cond in CONDS:
    acdc_imgs += sorted(glob.glob(os.path.join(IMG_ROOT, 'rgb_anon', cond, 'val', '**', '*.png'), recursive=True))
acdc_imgs = sorted(acdc_imgs)
print(f"ACDC val: {len(acdc_imgs)} (expect 406)")

# --- ExDark images ---
ex_imgs = []
for s in ["train", "valid", "test"]:
    ex_imgs += sorted(glob.glob(os.path.join(EX_ROOT, s, "images", "*.jpg")))
ex_imgs = sorted(ex_imgs)
print(f"ExDark: {len(ex_imgs)} (expect 7344)")

def ex_fid(p):
    parts = p.split(os.sep)
    return parts[-3] + "/" + os.path.splitext(parts[-1])[0]

def acdc_fid(p):
    return os.path.basename(p).replace('_rgb_anon.png', '')

def predict_set(img_list, pkl_path, key_fn, label):
    if os.path.exists(pkl_path):
        with open(pkl_path, "rb") as f:
            saved = pickle.load(f)
        if len(saved.get("preds", [])) == len(img_list):
            print(f"Reusing saved {label}: {len(saved['preds'])} images (no re-prediction).")
            return saved["preds"]
    out = []
    total = 0
    dropped = 0
    CHUNK = 50
    for start in range(0, len(img_list), CHUNK):
        chunk = img_list[start:start+CHUNK]
        for r, p in zip(model.predict(source=chunk, imgsz=640, conf=0.001, verbose=False, save=False, stream=True), chunk):
            b = r.boxes
            if b is None or len(b) == 0:
                out.append({"path": p, "fid": key_fn(p), "xyxy": [], "conf": [], "cls": []})
                continue
            xyxy, conf, cls = [], [], []
            for bb, cf, cc in zip(b.xyxy.cpu().tolist(), b.conf.cpu().tolist(), b.cls.cpu().tolist()):
                cc = int(cc)
                if cc not in COCO2BDD:
                    dropped += 1
                    continue
                xyxy.append(bb); conf.append(cf); cls.append(COCO2BDD[cc])
            total += len(cls)
            out.append({"path": p, "fid": key_fn(p), "xyxy": xyxy, "conf": conf, "cls": cls})
        with open(pkl_path, "wb") as f:
            pickle.dump({"preds": out}, f)
        torch.cuda.empty_cache()
        gc.collect()
        print(f"  {label} chunk done: {len(out)}/{len(img_list)} images, kept preds so far: {total}, dropped non-keep: {dropped} ({time.time()-T0:.0f}s)")
    print(f"Done {label}: {len(out)} images, kept preds {total}, dropped {dropped}")
    print("Saved:", pkl_path)
    return out

predict_set(day_strict, "/kaggle/working/rtdetr_daystrict_preds.pkl", lambda p: p, "day-strict")
predict_set(synth_imgs, "/kaggle/working/rtdetr_synth_preds.pkl", lambda p: p, "synth")
predict_set(test10k, "/kaggle/working/rtdetr_10k_preds.pkl", lambda p: p, "10k Night+Rain")
predict_set(acdc_imgs, "/kaggle/working/rtdetr_acdc_preds.pkl", acdc_fid, "ACDC val")
torch.cuda.empty_cache()
gc.collect()
predict_set(ex_imgs, "/kaggle/working/rtdetr_exdark_preds.pkl", ex_fid, "ExDark")
print(f"Total time: {(time.time()-T0)/60:.1f} min")
print("DONE step3-predict-rtdetr")
