# SSL-400 Sign Recognition (live webcam)

Recognises **83 Sri Lankan Sign Language signs** from a webcam: raise your hands, sign,
lower your hands — the sign is shown with its confidence and the next two guesses.

- Model: small BiGRU on MediaPipe pose + hand landmarks, trained on the SSL-400 dataset
- Accuracy (5-fold cross-validation): **90.3% top-1, 97.1% top-5** (original model: 91.5% / 98.0%) — on signers seen in the dataset;
  expect lower on new people (see [docs/PROJECT_NOTES.md](docs/PROJECT_NOTES.md))
- Runs in real time on an ordinary CPU; no GPU needed

The trained model and MediaPipe model files are included — **no dataset download or training
is needed to run the app.**

## Quick start

Requires **Python 3.11 or 3.12** (both tested) and a webcam.

**Linux / macOS**
```bash
git clone https://github.com/inushaPeiris/gesture-recognition-module-ssl400.git
cd gesture-recognition-module-ssl400
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python selftest.py      # should end with: ALL CHECKS PASSED
.venv/bin/python live_app.py
```

**Windows (PowerShell)**
```powershell
git clone https://github.com/inushaPeiris/gesture-recognition-module-ssl400.git
cd gesture-recognition-module-ssl400
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python selftest.py
.venv\Scripts\python live_app.py
```

> **WSL2 users:** WSL cannot see USB webcams. Create the venv and run `live_app.py` with
> **Windows** Python (as above). The Windows venv can point at the repo inside WSL
> (`\\wsl.localhost\<distro>\...`), but keep the venv itself on the Windows drive.

`selftest.py` checks that MediaPipe works and that the model gives the **same predictions as on the
machine it was trained on** (6 sample clips). If it passes, the app will behave the same.

## Using the app

1. Upper body in view, hands down → panel shows `ready`.
2. Raise your hands and sign → `RECORDING`.
3. Lower your hands (≈0.4 s). The **policy** ([policy.py](policy.py), settings in
   `runs/final_83signs_v2_energy/policy.json`) then sends the sign one of three ways:

| Route | When | What the app does |
|---|---|---|
| **accept** | both models name the same sign, confident, and it looks like a known sign | the word is added to the sentence |
| **verify** | not confident, or the two models disagree | shows 2–5 word chips; you choose |
| **unknown** | it does not look like any of the 83 signs | shows 2–5 chips **and** "6 = new sign" |

Keys while choosing (recognition pauses until you answer):

| Key | Action |
|---|---|
| `1`–`5` | that word is correct |
| `6` | none of these: type the name of a new sign, `Enter` saves, `Esc` goes back |
| `0` | skip (nothing is added or saved as a label) |
| *(no answer in 20 s)* | skipped as "unresolved" (change with `--verify-timeout`) |

Other keys: `SPACE` manual mode start / stop, `M` auto / manual mode, `Backspace` remove the last word,
`C` clear the sentence, `Q` / `Esc` quit.

**Feedback log.** Every sign is saved under `feedback/<date-time>/`: `events.jsonl` (route, top-5,
confidence, your answer, answer time) and `clip_XXXX.npz` (landmarks only, no images, same format as the
dataset). Only signs **you** labelled (a chosen word or a new sign) are marked `replay_eligible` for
retraining; auto-accepted, skipped and unanswered signs are not. `feedback/` is not committed (`.gitignore`).
Turn off with `--no-log`.

Options: `--camera 1` (another webcam), `--video file.mp4` (test on a recording: no questions, no log),
`--manual`, `--model path/model.pt`, `--policy path/policy.json`.
If there is no `policy.json` next to the model, the app falls back to the old rule (accept at ≥ 50 %, no unknown check).

Recognised signs: see [vocabulary.json](vocabulary.json).

## Calibrating the policy (no training)

`calibrate_policy.py` sets the policy thresholds for a trained model. It needs the 5-fold CV run of the same
training recipe (for the original model: `../4_training/reference/round1_cv5_e80_seed0/BiGRU`) and the **full** landmark set (all 383 signs,
from `Dataset - Landmarks.zip`; the 300 signs outside the vocabulary are used as "unknown signs"):

```bash
python calibrate_policy.py --cv-dir "../4_training/reference/round1_cv5_e80_seed0/BiGRU" \
    --clips "../4_training/data/clips.csv" --landmarks "Dataset - Landmarks" \
    --model runs/final_83signs/model.pt
```

(Unpack `../4_training/data.zip` into `../4_training/data` first.) It writes `policy.json`, `policy_data.npz`, `policy_report.json` (all numbers for the thesis) and
`policy_methods.csv` next to the model. Thresholds: the accept threshold keeps the error among auto-accepted
signs ≤ 5 % (90 % upper bound); the unknown threshold lets 95 % of known signs pass. The unknown signs are split
in two halves **by sign**: half A chooses the unknown-score method, half B is only used to report results, and
every number is cross-fitted (thresholds learned on the other folds).

Result for the original model (`runs/final_83signs`): unknown signs auto-accepted as a wrong word fall from 48.8 % to 44.5 %, and known
signs auto-accepted fall from 92.7 % to 90.5 %. This is only a small gain: a threshold alone cannot catch most
unknown signs, because the model is very confident on many of them. A bigger gain needs retraining (for example
with outlier exposure).

## Retraining with camera-angle augmentation

`train.py` now also rotates the 3D landmarks (yaw ±20°, pitch ±10°, 70 % of clips) during training, because the
current model drops from 91.8 % to 56 % at a 15° camera yaw.
`python train.py final --out runs/final_83signs_cam --epochs 80 --landmarks <landmarks> --csv <MP CSV folder>`
trains the final model locally (~15 min on CPU; use the same epochs as the CV run you calibrate with);
`--no-camera-aug` gives the old recipe. For the thesis numbers, run the
Colab notebooks in `../2_supporting_results/round1_bigru_vs_stgcn/notebooks_and_code` (they train the CV run **and** the final model with the same recipe), then:

1. copy the final model to `runs/final_83signs_cam/model.pt`,
2. run `calibrate_policy.py` with `--cv-dir .../cv5_e80_seed0_cam/BiGRU --model runs/final_83signs_cam/model.pt`,
3. run `python live_app.py --model runs/final_83signs_cam/model.pt`.

To make it the default model, replace `runs/final_83signs/` with it and run `python selftest.py --record` once.

## Framework v2: unknown-sign training, ST-GCN veto, conformal chips

The folder `../4_training` (notebook `trained_run_record.ipynb`) trains and evaluates three additions:

| Addition | In the app |
|---|---|
| **BiGRU-OE**: cosine (class-centre) output layer + outlier exposure on 99 signs outside the vocabulary (`train.py --head cosine --oe-csv ...`) | `model.pt`; `pipeline.py` reads the output layer type from the checkpoint |
| **ST-GCN veto**: a sign is auto-accepted only when the ST-GCN names the same sign | `stgcn_veto.pt` (+ [stgcn_hands.py](stgcn_hands.py)); loaded when `policy.json` has a `veto` entry |
| **Conformal chips**: 2–5 candidate words (clustered split conformal). The full sets contain the right sign for 98.4 % of clips; the list shown, capped at 5 words, for 96.9 % | `policy.json` → `chips`; `decision["top"]` holds the chips, `decision["top5"]` the 5 most probable signs |

**This copy already uses that model by default**: `runs/final_83signs_v2_energy/`. Its policy uses the *energy* score for
unknown signs. (The notebook's own export, `final_83signs_v2.zip`, uses the weaker *knn* score; do not use it.)
The original model is kept as a backup: `python live_app.py --model runs/final_83signs/model.pt`.
A v1 `policy.json` (from `calibrate_policy.py`) still works as before. The feedback log also records the chips,
the conformal set size, the veto model's sign and why the app asked (`reason`).

## Repository layout

| Path | Purpose |
|---|---|
| `live_app.py` | Webcam / video app with accept / verify / unknown and the feedback log |
| `pipeline.py` | Letterbox → MediaPipe → sign segmentation → classifier (shared by app and tests) |
| `policy.py` | Accept / verify / unknown decision (temperature, thresholds, unknown-sign scores, conformal chips, veto) |
| `stgcn_hands.py` | ST-GCN (pose + hands graph), the veto model of policy v2 |
| `calibrate_policy.py` | Sets the policy thresholds for a model (no training) |
| `runs/final_83signs/policy*.{json,npz,csv}` | Calibrated policy for the shipped model, and its report |
| `features.py` | Landmarks → model input (shared by training and app) |
| `runs/final_83signs_v2_energy/` | **Model used by the app**: BiGRU-OE, ST-GCN veto and policy v2 |
| `runs/final_83signs/model.pt` | Original model (backup) |
| `mp_models/` | MediaPipe pose + hand models (Apache-2.0, from Google) |
| `selftest.py`, `tests/` | Install check with sample landmark clips and expected outputs |
| `train.py` | Cross-validation and final training (needs the dataset) |
| `extract_landmarks.py` | Videos → landmark files (needs the dataset) |
| `eval_pipeline.py` | End-to-end test of the live path on dataset videos |
| `vocabulary.json`, `vocabulary_candidates.csv` | Chosen vocabulary and the per-sign evidence behind it |
| `runs/cv1_83signs/` | Cross-validation report (`per_sign.csv`, `metrics.json`, `log.txt`) |
| `analysis/` | Feasibility-study scripts |
| `docs/PROJECT_NOTES.md` | **Everything we did, decisions, assumptions, limitations, how to retrain** |
