# Calibrating Object Detector Confidence under Day-to-Night Shift

Code for the paper **"Calibrating Object Detector Confidence under Day-to-Night Shift: A Synthetic-Night Study on BDD100K, ACDC, and ExDark"** by Hafiz Muhammad Ishaq (University of Education, Lahore, Pakistan). Submitted to IEEE Transactions on Intelligent Transportation Systems (T-ITS).

## What this is

Object detectors report a confidence with every box, and downstream systems trust it. This code asks how reliable that confidence is when the scene shifts from day to night, and whether it can be repaired.

The main method is **T+b**: a per-image temperature-and-bias calibrator. Both the temperature and the bias are linear in standardised image brightness, fitted on synthetic night images (generated deterministically from day images). It is compared against day-fitted Platt scaling, isotonic regression, and temperature scaling, plus raw confidence.

Headline result (fine-tuned YOLOv10m, 15-bin ECE — Table I of the paper):

| Test set | Raw | Platt-day | Isotonic-day | T+b |
|---|---|---|---|---|
| BDD100K 10k Night+Rain | 0.1497 | 0.0274 | 0.0226 | **0.0129** |
| ACDC val | **0.0601** | 0.2368 | 0.2341 | 0.2210 |
| ExDark | **0.0281** | 0.1563 | 0.1517 | 0.1633 |

The honest finding: T+b wins only on BDD-like shift. On ACDC and ExDark, raw confidence is best calibrated. The same pattern repeats across three COCO-pretrained detectors (YOLO11, RT-DETR-L, Faster R-CNN): T+b always beats raw confidence, but day-fitted Platt calibration wins on BDD100K and ExDark.

## Detectors and datasets

- **YOLOv10m**, fine-tuned on day-only BDD100K.
- **YOLO11m, RT-DETR-L, Faster R-CNN (ResNet-50-FPN v2)** with COCO-pretrained weights, no fine-tuning.
- Test sets (all public): **BDD100K** 10k validation (4,381 Night+Rain images), **ACDC** validation (406 images: night/rain/fog/snow), **ExDark** (7,344 low-light images). 13,453 images in total across the five prediction sets.

## Files

| File | What it does |
|---|---|
| `step3_rtdetr_predict_cell.py` | RT-DETR-L predictions over all 5 image sets (also generates the synthetic-night images, Preamble 2, deterministic seed 1) |
| `step3_frcnn_predict_cell.py` | Faster R-CNN predictions over all 5 image sets (same preambles, same sets) |
| `step3_calib_yolo11_cell.py` | Calibration for YOLO11: Platt-day, Isotonic-day, Temperature, T+b; ECE, AUROC, mAP@50, 1,000-resample bootstrap |
| `step3_calib_rtdetr_cell.py` | Same calibration for RT-DETR-L |
| `step3_calib_frcnn_cell.py` | Same calibration for Faster R-CNN |
| `step3_seeds_cell.py` | 3-seed bootstrap + extra metrics (Brier, D-ECE, LaECE, mAP@50:95, mAP@75, risk-coverage, failure analysis). Set `DETECTOR` on line 17 to switch detector |
| `make_figures.py` | Builds all paper figures (matplotlib) |
| `build_pdf.py` | Builds the 12-page draft PDF from the paper Markdown (reportlab) |
| `cell_02_brightness_ece.py` | Sequel diagnosis, Experiment 1: brightness vs ECE (v5 definition), tercile bootstraps, decile tables |
| `cell_03_glare_confounders.py` | Sequel diagnosis, Experiment 2: glare / bright-spot confounders |
| `cell_04_global_vs_binned_tb.py` | Sequel diagnosis, Experiment 3: global T+b vs per-tercile T+b, plus the ACDC-fit diagnostic |
| `cell_05_synth_gap_stats.py` | Sequel diagnosis, Experiment 4: what synthetic night is missing (blur / noise / bloom terciles) |
| `cell_06_save.py` | Saves all diagnosis outputs into the private Kaggle dataset `ishaqedu/sequel-diagnosis-results` |
| `cell_07_step2_mixed_fit.py` | Sequel Step 2: mixed real-night fit (150 images/set) + noise-conditioned T+b |
| `cell_08_step2_save.py` | Saves Step 2 outputs as a new version of the private dataset |
| `cell_09_step2b_big_fit.py` | Sequel Step 2b: larger mixed fit (300 images/set) + noise, head-to-head vs Step 2 |
| `cell_10_step2b_save.py` | Saves Step 2b outputs as a new version of the private dataset |

## Sequel paper: diagnosing the real-night gap

The follow-up paper **"The Real-Night Gap: Diagnosing the Failure of Brightness-Conditioned Calibration on ACDC and ExDark"** (same author, submitted to T-ITS) asks why T+b fails on real night. Its diagnosis cells are `cell_02`–`cell_10` above, run in the same Kaggle notebook, in order, after the restore cell.

Headline finding: the failure is dataset-dependent (real vs synthetic night), not brightness-dependent; fitting data, not temperature, is the gap. A mixed real-night fit beats the synthetic-night T+b everywhere but still cannot beat raw confidence on ExDark; only the noise-conditioned fit on the larger mixed set meets the success criterion, and only for fine-tuned YOLOv10m. The diagnosis itself is the contribution.

The diagnosis outputs (CSVs, JSONs, figures) live in the private Kaggle dataset `ishaqedu/sequel-diagnosis-results` (23 files, available on request). Cell 01 (the restore cell) is intentionally not in this repo: it handles Kaggle API credentials.

Each `step3_*_cell.py` is one Kaggle notebook cell: self-contained, run one at a time, in order.

## How to run

The cells were run in the Kaggle notebook https://www.kaggle.com/code/ishaqedu/notebookfbfea780c2/edit (GPU T4 x2). Order: predict cells, then calibration cells, then the seeds cell.

You need:

1. The public datasets above (BDD100K, ACDC, ExDark).
2. The fine-tuned YOLOv10m weights (`best_day_only.pt`, Kaggle dataset `ishaqedu/best-day-only-weights`, private).
3. The prediction files (Kaggle datasets under `ishaqedu/`, private): `step2-pickles`, `ft10k-preds`, `acdc-preds`, `exdark-preds`, `yolo11-preds`, `rtdetr-preds`, `frcnn-preds`, `calib-results`, `yolo11-seeds-results`, `rtdetr-seeds-results`, `frcnn-seeds-results`.

The synthetic-night images are generated deterministically (seed 1) from BDD100K day images by Preamble 2 of the predict cells (gamma / scale / noise + glare); the same code also restores them from the `synth-night-v2` dataset if present.

Method in every calibration cell: greedy IoU ≥ 0.5 matching; Platt-day + Isotonic-day fitted on day-strict (346 images); Temperature + T+b fitted on synthetic night (976 images); ECE with 15 bins; bootstrap with 1,000 resamples, three seeds, paired ECE differences. A verdict is claimed only if the whole 95% confidence interval lies on one side of zero.

## What is NOT in this repo

- **YOLO11 predict cell file.** The YOLO11 predictions were run from a notebook cell that was never saved as a file. The RT-DETR and Faster R-CNN predict cells in this repo show the identical procedure (same sets, same preambles, same matching).
- **YOLOv10m fine-tuning script as a standalone file.** Fine-tuning ran in the Kaggle notebook linked above; the resulting weights are in the private dataset named above. This repo contains the evaluation and calibration code that reproduces the paper's tables from the predictions.
- **Prediction files and datasets.** The `.pkl` prediction files live in the private Kaggle datasets listed above, not here.
- **The paper text.** The paper is under review; this repo holds its code only.

## Contact

Hafiz Muhammad Ishaq — ORCID [0009-0004-1726-8879](https://orcid.org/0009-0004-1726-8879)
