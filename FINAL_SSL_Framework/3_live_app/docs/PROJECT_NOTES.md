# Project notes — SSL-400 sign recognition

What was done, in order, with the decisions and assumptions behind each step and the evidence
for them. Numbers come from the scripts in this repo (`analysis/`, `train.py`, `eval_pipeline.py`).

**Goal:** open the camera, the user performs a sign and pauses, the system outputs the recognised sign.

**Outcome:** a live app recognising 83 signs, 91.5% top-1 / 98.0% top-5 in cross-validation,
real-time on CPU.

---

## 1. Dataset review

The project started with `Dataset - MP - CSV/` (the SSL-400 dataset as MediaPipe CSVs).

| Finding | Detail |
|---|---|
| Size | 4,236 CSV files, 383 sign classes in 16 categories (Nouns, Verbs, Colors, ...) |
| Format | One file per recording; one row per frame; 33 cells per row, each `[x, y, z, visibility]` — MediaPipe **Pose** only. No header. |
| Clip length | 10–259 frames (median 63) |
| Integrity | No corrupt or empty files |
| **No finger data** | Only the 33 body landmarks; each hand is 4 rough points (wrist, thumb, index, pinky). Signs that differ by handshape can't be told apart well. |
| Low visibility | In 16.7% of frames both wrists have visibility < 0.5 |
| **Very imbalanced** | Median 7 samples/class; 30 classes have 1 sample; only 121 have ≥10 and 80 have ≥20; largest: Thank you 116, Hello 102 |
| **Duplicates** | 42 groups of byte-identical files; **23 groups span different classes** — mostly synonyms sharing one sign (Phone/Telephone, Choice/Choose, Internet/Network, Food/Eat, Let/Allow, Until/To ...), plus at least one apparent mislabel (Cough/Beautiful) |
| **No signer IDs** | Can't split train/test by person |

## 2. Feasibility baseline (original CSVs)

ExtraTrees on hand-made features (upper-body landmarks normalised to shoulders, resampled to 24
frames, plus velocities), 5-fold stratified CV, after removing exact duplicates.

| Vocabulary | Classes | Top-1 | Top-5 |
|---|---|---|---|
| ≥30 samples | 24 | 78.3% | 95.6% |
| ≥20 samples | 78 | 72.6% | 91.0% |
| ≥10 samples | 121 | 69.6% | 86.5% |
| ≥5 samples | 239 | 58.9% | 75.4% |

Weakest signs were handshape-dependent (Look, Cut, Purple, Green, "1. one", Day at 15–25%).

**Verdict at this stage:** feasible for a limited vocabulary (~50–80 signs), not for all 383.

**Decision:** the project owner accepted a **limited vocabulary**.

## 3. Original videos and landmark re-extraction

The owner supplied `Dataset - Original/` (600 MB).

| Check | Result |
|---|---|
| Match to CSVs | All 4,236 match 1:1 by folder + file name |
| Decoding | All decode (H.264, mix of .mp4/.mov) |
| Format | **All 512×512, 10 fps, ~3.2 s (29–33 frames)**, letterboxed (black bars), several signers and backgrounds |

**Finding:** these are standardised copies, not raw recordings (the CSVs have a median of 63 rows,
so they came from a different, higher-fps source).

**Hand-detection test** (MediaPipe HandLandmarker on 120 random videos, counting only frames where
a hand is raised):

| Approach | Frames with a hand found (mean) | Videos with ≥70% | Videos <30% |
|---|---|---|---|
| Full frame | 90% (median 100%) | 89% | 3% |
| Upper-body crop, upscaled | 89% | 90% | 3% |

**Decisions**
- **Re-extract landmarks from the videos** (pose 33 + 21 points per hand) and train on those
  instead of the CSVs — fixes the missing-handshape problem.
- **Use the full frame, no crop** — cropping didn't help, so keep it simple.
- **IMAGE mode** (each frame independent) for MediaPipe — simplest, and identical in training and live use.
- The standardised 512×512 / 10 fps format is treated as an **advantage**: the live app can
  reproduce it exactly (letterbox camera frames to 512×512, sample at 10 fps), whereas the CSVs'
  extraction settings are unknown.

**Compute decision (extraction):** Colab T4 vs this machine. MediaPipe's pip package runs on
CPU on Linux, so the T4 GPU would mostly idle, and free Colab has 2 vCPUs vs 4 here. Benchmark:
17.2 frames/s with 4 workers here vs 12.7 with 2. → **ran locally**.

**Extraction result** (`extract_landmarks.py`, 110 min, 4 workers):
- 4,236/4,236 videos, 0 errors, 29–33 frames each
- Pose found in 99.6% of frames
- A hand found in 72% of all frames (rest frames with hands down count as misses)
- 118 videos (~3%) have a hand in <20% of frames, concentrated in Again (17), Hello (16), Thank you (16), I (13), Wrong (12), Want (11), You (9)

Output format: one `.npz` per video with `pose (T,33,4)`, `left_hand (T,21,3)`, `right_hand (T,21,3)`
(NaN where not found), plus `manifest.csv` with per-video coverage.

## 4. Baseline with hand landmarks

Same samples, same ExtraTrees, 5-fold CV:

| Vocabulary | Old CSV (pose) | Video pose only | **Video pose + hands** | Top-5 (pose+hands) |
|---|---|---|---|---|
| 24 signs | 78.3% | 77.9% | **86.9%** | 98.6% |
| 78 signs | 72.6% | 72.5% | **83.3%** | 96.1% |
| 121 signs | 69.6% | 68.2% | **79.8%** | 93.5% |
| 239 signs | 58.9% | 59.0% | **69.1%** | 84.9% |

Video pose-only ≈ old CSV → the video extraction is sound; the **+10 points come from the hands**.
Handshape signs gained most (Look 37→89%, Green 29→82%, Day 36→73%, Cry 22→67%, "1. one" 10→50%).

## 5. Training compute decision

Measured on real data: BiGRU ≈ 5–6 s/epoch (80 signs), Transformer ≈ 8 s/epoch. One full
training ≈ 10–15 min; 5-fold CV ≈ 1 h.

**Decision: train on this machine, not Colab T4.** The model (~560k params) and data (~20 MB) are
tiny, a GPU would save minutes per run, and Colab's overhead (upload, reinstall, disconnects)
would cancel that out. `train.py` auto-detects CUDA, so Colab remains an option.

## 6. Vocabulary selection

Per-sign evidence is in `vocabulary_candidates.csv` (samples, low-hand videos, baseline accuracy,
most-confused signs). Grouping (baseline pose+hands accuracy):

| Group | Count | Rule |
|---|---|---|
| Core | 62 | ≥20 unique samples and ≥70% accuracy |
| Weak | 16 | ≥20 samples, <70% |
| Optional additions | 5 | 15–19 samples, ≥85% (Camera, Suit, Doctor, Book, Ceiling fan) |
| Excluded | 12 + all smaller classes | too few samples |

**Decisions**
- **Train on all 83** (core + weak + optional) and let the real sequence model decide what to prune,
  because the baseline is crude and training is cheap.
- **Pruning rule: drop signs <60% accuracy in CV.** Rationale: the owner said none of the weak
  signs are essential and accuracy matters most.
- **Merge Phone → Telephone** (they share the same recordings). Other synonym pairs are too small to matter.
- **Hour vs Time:** the owner wasn't sure if they are the same sign. Kept separate; if Time stayed weak
  it would be **dropped rather than merged**, since merging without knowing could produce a wrong
  output label. (Final CV: Hour 97%, Time 76% → both kept.)
- **Duplicates:** byte-identical recordings under different output labels are ambiguous → all copies
  dropped; identical copies within one label → one kept. (Detected via CSV file hashes.)

Final vocabulary: `vocabulary.json` (83 signs, 2,484 clips after de-duplication).

## 7. Model and training

**Features** (`features.py`, 178 values per frame, 32 frames per clip):
- Upper-body pose landmarks 0–22 (x, y), centred on the shoulder midpoint and divided by shoulder width
- Per hand: 21×3 handshape relative to the wrist and divided by hand size (wrist→middle-finger base),
  wrist position relative to the shoulders, and a hand-present flag
- Missing hands: gaps ≤3 frames interpolated, longer gaps zeroed with present=0
- Length: centre-crop or edge-pad to 32 frames (3.2 s at 10 fps)

**Model** (`train.py`, `SignGRU`): LayerNorm → Linear(178→128)+ReLU → 2-layer bidirectional GRU (128)
→ mean+max pooling over time → Linear → 83 classes. ~560k parameters.

**Training:** AdamW (lr 2e-3, weight decay 1e-2), OneCycle schedule, batch 64, 80 epochs,
label smoothing 0.1.

**Augmentation** (on raw landmarks): same random rotation ±10°, scale 0.85–1.15 and shift ±0.05 for body
and hands; speed change 80–120%; 10% of hand frames dropped (simulates missed detections); small jitter.
**No horizontal mirroring** — it would swap left/right hands, which can change a sign's meaning.

**Why a BiGRU:** reached the best baseline accuracy within ~30 epochs and was faster per epoch than
the Transformer on CPU.

**Cross-validation result** (`runs/cv1_83signs/`, 5 folds, 55 min):

| | Top-1 | Top-5 |
|---|---|---|
| Quick baseline, 78 signs | 83.3% | 96.1% |
| **BiGRU, 83 signs** | **91.5%** | **98.0%** |

- Folds: 89.7–93.2%
- 74/83 signs ≥80%; **none below 60% → nothing pruned**
- Weakest: 1. one 65% (vs 2. two), Ring 65% (vs Cook), Cut 66% (vs Ring), Book 69% (vs Meet),
  Purple 72% (vs White), Monday 75%, Time 76% (vs Hour)

The stricter option of dropping the four signs below 70% (≈93% expected with 79 signs) was offered and not taken.

**Final model:** trained on all 2,484 clips (14 min) → `runs/final_83signs/model.pt` (2.2 MB).
Inference: 5.7 ms per clip on one CPU thread.

## 8. Live app design

Principle: **the live input must look like the training data.**

| Choice | Why |
|---|---|
| Letterbox camera frames to 512×512 | Dataset videos are letterboxed 512×512 |
| Sample at 10 fps (newest frame, background reader thread) | Dataset is 10 fps; reading in a thread avoids lag build-up |
| **Do not mirror before MediaPipe**; mirror only the preview | Dataset videos are unmirrored, so MediaPipe's left/right labels match training |
| Same MediaPipe models/thresholds/hand-selection rule as extraction | Identical landmarks |
| Same `features.py` | Identical model input |

**Sign segmentation ("pause a gesture")** — `pipeline.Segmenter`:
- A hand is *active* when its wrist is above a rest line at shoulder height + 0.9 × shoulder width.
  This doesn't need the hips, so it works seated. The pose wrist is used as a backup when the hand model misses.
- Recording starts after a hand is active for 2 frames, and includes 6 frames of pre-roll (dataset
  clips start in rest pose).
- Recording ends after 4 inactive frames (~0.4 s hands down = the pause), or at 6 s maximum.
- Clips with <4 active frames are ignored (accidental movements).
- Clips longer than 32 frames are time-compressed to 32 rather than cropped, so a slow signer's sign isn't cut.
- A manual mode (SPACE start/stop) is the fallback for signs where the hands never drop.

**Output:** top-1 with confidence plus the next 2. Below 50% it is shown as "not sure".

**End-to-end check** (`eval_pipeline.py`, 150 dataset videos streamed through the live code):
segmentation found exactly one sign in 98% of videos (1 none, 2 split). Accuracy was 100%, but this is
**inflated** because the final model was trained on these videos. The test checks the plumbing, not accuracy.
The same check also passed with Windows Python.

## 9. Environments

| Item | Decision / reason |
|---|---|
| `requirements.txt` | Pinned to training versions: mediapipe 1.2.3, torch 2.15.0 (CPU), scikit-learn 1.9.1 |
| numpy | `>=2.0`, not pinned: numpy 2.5 has no Python 3.11 wheels; the version doesn't affect results |
| Python | 3.12 (Linux, training) and 3.11 (Windows, live app) both tested |
| WSL2 | No webcam access in WSL2 (`/dev/video*` absent). The live app runs with **Windows** Python; Linux is used for training and headless tests. |
| MediaPipe models | Stored in `mp_models/` so a clone needs no download and always uses the exact files used in training |
| Reproducibility | `selftest.py` checks that a fresh install reproduces the original top-3 predictions and probabilities (tolerance 1e-3) on 6 sample landmark clips |

## 10. What is and isn't in the repository

- **Included:** all code, the trained model, the MediaPipe models, the vocabulary, CV reports,
  analysis scripts, and 6 small landmark-only sample clips for the self-test (body-point coordinates,
  no images).
- **Not included:** `Dataset - MP - CSV/`, `Dataset - Original/`, `Dataset - Landmarks/` (~1.5 GB;
  the videos show real people). They are only needed to retrain, extract or re-run the analysis.
  Place them in the repo root under those exact names.

## 11. Assumptions and known limitations

1. **Accuracy is likely optimistic.** No signer IDs exist, so the same person's recordings appear in
   both training and test folds. Real accuracy on new signers is unknown until tested with people outside the dataset.
2. **Small data per sign** (15–116 clips). The weakest signs (1. one, Ring, Cut, Book, Purple) will
   be the least reliable live.
3. **Handedness:** assumes the user signs like the dataset signers. A left-handed signer mirrors the sign; not handled.
4. **Segmentation assumes the hands drop between signs.** Signs performed with the hands kept low,
   or continuous signing without lowering the hands, need manual mode. Isolated signs only; no sentences.
5. **Speed:** the app expects about 10 processed fps. Much slower machines change the apparent signing
   speed. Training covered 80–120% speed, and the panel warns below 7 fps.
6. **Hour/Time** may be the same sign in SSL. Not confirmed; kept separate.
7. **Synonym duplicates** other than Phone/Telephone were removed rather than merged (those signs aren't in the vocabulary).
8. **Live testing:** the app was run by the project owner on a Windows webcam. No formal accuracy
   measurement with new signers has been done yet.

## 12. How to reproduce / retrain

Needs the datasets in the repo root (see §10) and `scikit-learn` (in requirements).

```bash
# 1. landmarks from videos (~2 h on 4 CPU cores; resumable)
python extract_landmarks.py --videos "Dataset - Original" --out "Dataset - Landmarks"

# 2. cross-validation -> runs/<name>/per_sign.csv, metrics.json (~1 h)
python train.py cv --out runs/cv_new --epochs 80

# 3. edit vocabulary.json if pruning, then train the final model (~15 min)
python train.py final --out runs/final_new --epochs 80

# 4. point the app at it, or replace runs/final_83signs/model.pt
python live_app.py --model runs/final_new/model.pt

# 5. after replacing the shipped model, re-record the self-test expectations
python selftest.py --record

# end-to-end check of the live path on dataset videos
python eval_pipeline.py --n 150
```

## 12b. Framework v2 (December 2026): unknown-sign training, veto, conformal chips

Code added for the thesis framework, all backward compatible (the shipped model and the v1 policy behave
exactly as before; `selftest.py` passes unchanged):

| File | Change |
|---|---|
| `train.py` | `--head cosine` (logits = 16 × cosine to a learned sign centre) and outlier exposure (`--oe-csv/--oe-root/--oe-groups/--oe-weight`): each batch also takes clips of signs outside the vocabulary, pushed towards the uniform output. Without these options the random numbers are those of the original recipe |
| `policy.py` | Policy v2: conformal candidate sets (`fit_conformal`: marginal / class-wise / clustered, LAC score) shown as 2–5 chips, and the ST-GCN veto (auto-accept only if both models agree). `decide()` returns `top` (= chips) and `top5` |
| `pipeline.py` | Reads the output-layer type from the checkpoint; loads `stgcn_veto.pt` when the policy names it (sha1-checked) |
| `features.py` | `prepare_clip(..., feature_fn)` builds the ST-GCN input with the same time compression |
| `stgcn_hands.py` | Copied from the Colab code (the veto model) |
| `live_app.py` | Logs chips, conformal set size, veto and the reason for asking; shows "the two models disagree" |

Training and evaluation run in Colab (`../4_training/trained_run_record.ipynb`). The app uses the result in
`runs/final_83signs_v2_energy/` (model, veto model, policy v2 with the energy score).

## 13. Possible next steps

- Test with several people **not** in the dataset to get a real accuracy figure.
- Collect more clips for the weakest signs, and add signer IDs to any new recordings.
- Confirm Hour/Time with an SSL signer, and merge them if they are the same sign.
- Optional stricter vocabulary (drop the signs below 70% → ~79 signs, ~93%).
