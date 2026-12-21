# drive_upload — BiGRU vs ST-GCN evaluation on Colab

A self-contained folder: upload it to Google Drive and run the notebooks in Colab.
Each model is **trained and evaluated individually** first, then a third notebook compares them and draws
every comparison figure for the thesis. Nothing in the original projects is changed.

## How to run

1. Upload the whole `drive_upload` folder to the root of **My Drive**, so you get
   `MyDrive/drive_upload/...` (if you put it elsewhere, edit `PROJECT` in the first code cell of each notebook).
2. In Colab: Runtime → Change runtime type → **T4 GPU**, then **Run all** for, in this order:

   | Notebook | What it does | Approx. time (T4) |
   |---|---|---|
   | `1_train_BiGRU.ipynb` | Trains the BiGRU alone (5-fold CV) and draws its individual figures | ~45–75 min |
   | `2_train_STGCN.ipynb` | Trains the ST-GCN alone (5-fold CV) and draws its individual figures | ~45–90 min |
   | `3_evaluation_comparison.ipynb` | No training: loads both, comparison figures, statistical tests, previous-study figures | ~5 min |

   Notebooks 1 and 2 are independent (separate Colab sessions are fine). Notebook 3 needs both finished.
3. If Colab disconnects, reconnect and **Run all** again: finished folds are kept on Drive and skipped.
4. Optional first check: set `QUICK_TEST = True` in all three notebooks (2 folds × 2 epochs, ~5–10 min each), run them, then set it back to `False`.
   Quick-test results go to their own folder and never mix with the real run.

Outputs (PNG 300 dpi + PDF figures, CSV/JSON tables, also downloaded as a zip at the end of each notebook):

```text
MyDrive/drive_upload/results/cv5_e80_seed0/
├── BiGRU/       fold_1..5/ (model.pt, oof.npz, history, robustness)  figures/  tables/
├── ST-GCN/      fold_1..5/ ...                                        figures/  tables/
└── comparison/  figures/  tables/
```

## What is in the folder

| Path | Content |
|---|---|
| `1_train_BiGRU.ipynb`, `2_train_STGCN.ipynb`, `3_evaluation_comparison.ipynb` | The notebooks (see above) |
| `code/features.py`, `code/train.py`, `code/vocabulary.json` | **Unchanged copies** of the shipped BiGRU code (`gesture-recognition-module-ssl400`) |
| `code/stgcn_hands.py` | ST-GCN (same architecture as `report-mc/ssl400-research/src/models/stgcn.py`) on a 65-node pose + hands graph |
| `code/experiment.py` | Cross-validation of one model, learning curves, MC Dropout, robustness tests, latency |
| `code/report.py` | Metrics, statistical tests, all figures |
| `data/clips.csv` | The 2,484 de-duplicated clips of the 83 signs (same rules as `train.load_dataset`), with category |
| `data/landmarks/` | Their MediaPipe landmark files (`.npz`, pose + both hands) |
| `data/extraction_manifest.csv` | Per-video extraction statistics (hand coverage) |
| `baseline_bigru/final_83signs/model.pt` | The trained, deployed BiGRU (used for the latency figure) |
| `baseline_bigru/cv1_83signs/` | The original BiGRU CV report (91.5 %), used to check the re-run reproduces it |
| `previous_stgcn_results/` | Saved results of the earlier pose-only ST-GCN study (seeds, uncertainty, robustness, ablation, HITL, continual learning, latency) |

## Evaluation protocol

- 83 signs, 2,484 clips, **5-fold stratified CV**, seed 0 — the same folds as `train.py cv`.
- Both models: 80 epochs, AdamW + OneCycle, batch 64, label smoothing 0.1, `train.augment`, no early stopping,
  last-epoch model evaluated on the held-out fold.
- Learning rate / weight decay: BiGRU 2e-3 / 1e-2 (as shipped), ST-GCN 1e-3 / 1e-4 (as in the earlier ST-GCN study).
- **Trained individually, compared paired:** each model has its own run, but both use the same folds, the same
  batch order, and augmentation random numbers seeded per (seed, epoch, clip), so every clip gets the same
  augmentation in the same epoch for both models; robustness tests use identical perturbed clips.
- Uncertainty: softmax, predictive entropy, temperature scaling (T cross-fitted on the other folds) and
  MC Dropout (20 passes; entropy and mutual information), the same four methods as the earlier ST-GCN study.
- Robustness, including **camera angle**: yaw / pitch by rotating the 3D landmarks (MediaPipe z), plus roll,
  jitter, scale, speed, missed hand detections and dropped frames, on each fold's held-out clips.
- Held-out folds are also scored every epoch, **only** to draw learning curves (no model selection).
- Note: the augmentation random numbers are drawn per clip (so data loading can run in parallel), so the
  BiGRU re-run is statistically equivalent to, not bit-identical with, the original 91.5 % run. Figure 24 checks this.

### The ST-GCN input

Nodes: pose 0–22 (upper body, as the BiGRU), 21 `left_hand` + 21 `right_hand` joints. The hand wrists are
joined to pose wrists 15/16 (checked on the data: MediaPipe's `left_hand` sits on pose wrist 15 in 89 % of frames,
`right_hand` on 16 in 97 %), and the face is joined to the shoulders.
Six channels per node: position relative to the shoulders, wrist-relative hand shape and a present flag. They are
built from the same normalisation and gap-filling rules as `features.py`, so both models get the same information.

## Figures produced

Notebooks 1 and 2 draw the single-model versions; notebook 3 draws all of them with both models (08, 10, 23 and P01–P10 only there).

| # | Figure | # | Figure |
|---|---|---|---|
| 01 | Dataset overview (clips per sign / category, hand coverage) | 14 | Accuracy vs clips per sign |
| 02 | Learning curves (loss, accuracy, macro-F1, LR) | 15 | Reliability diagrams + ECE |
| 03 | Generalisation gap | 16 | Confidence of correct vs wrong |
| 04 | Accuracy per fold | 17 | Risk–coverage + threshold sweep |
| 05 | Metric summary with 95 % bootstrap CIs | 18 | Error-detection ROC |
| 06 | Top-k accuracy | 19 | Robustness curves (8 perturbation types) |
| 07 | Confusion matrix (one per model) | 20 | Accuracy drop at strongest perturbation |
| 08 | Confusion difference | 21 | Parameters, size, CPU/GPU latency, training time |
| 09 | Most frequent confusions | 22 | t-SNE of embeddings + silhouette |
| 10 | Per-sign accuracy scatter | 23 | McNemar table + fold-by-fold comparison |
| 11 | Per-sign accuracy, sorted | 24 | BiGRU reproducibility vs original run |
| 12 | Per-sign accuracy / F1 distributions | 25 | Cross-study summary (incl. pose-only ST-GCN) |
| 13 | Accuracy by category | P01–P10 | Previous ST-GCN: seeds, curves, uncertainty, risk–coverage, robustness, ablation, HITL, continual learning, latency, confusion |
| 26 | Uncertainty methods: ECE, NLL, Brier, AURC, AUROC, coverage at 5 % risk | 27 | Risk–coverage per uncertainty method |
| 28 | Reliability: softmax vs temperature scaling vs MC Dropout | 29 | MC Dropout mutual information, correct vs wrong |
| 30 | Camera angle (yaw / pitch / roll), incl. previous ST-GCN yaw 15°/30° | | |

Tables (`tables/`): `metrics_summary.csv`, `metrics_with_ci.csv`, `paired_tests.json`, `per_sign.csv`,
`per_category.csv`, `selective_prediction.csv`, `uncertainty_methods.csv`, `temperatures_per_fold.json`,
`robustness.csv`, `camera_angle.csv`, `latency.json`, `efficiency.csv`, `cross_study_summary.csv`.
