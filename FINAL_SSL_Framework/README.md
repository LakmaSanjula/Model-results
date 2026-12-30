# Uncertainty-aware human-in-the-loop sign recognition (SSL400): final folder

Start with [5_documents/PROJECT_SUMMARY.md](5_documents/PROJECT_SUMMARY.md): what was done, the novel points, the results and the limits.

The full thesis draft is [5_documents/THESIS_DRAFT.md](5_documents/THESIS_DRAFT.md). Parts still to be written are marked **[TO DO]**.

| Folder | What is inside |
|---|---|
| `1_novel_results/` | **Tables and figures for the novel contributions.** Use these numbers in the thesis |
| `2_supporting_results/` | Recognition, calibration, robustness and camera-angle results; the BiGRU vs ST-GCN comparison; the first ST-GCN study |
| `3_live_app/` | The webcam app, with the final model and corrected policy as default |
| `4_training/` | Code, data (`data.zip`), trained models of every fold, HITL results and the training notebook (`trained_run_record.ipynb`) |
| `5_documents/` | Thesis draft, project summary, proposal and proposal feedback |

## Which file for which result

| Result | Table (`1_novel_results/tables/`) | Figure (`1_novel_results/figures/`) |
|---|---|---|
| Unknown-sign rejection, step by step | `novelty1_unknown_sign_ablation.csv` | `novelty1_unknown_sign_ablation` |
| Comparison of unknown-sign scores | `novelty1_unknown_score_methods.csv` | `novelty1_unknown_score_distributions` |
| Human-in-the-loop learning, 3 seeds | `novelty2_hitl_final_round_summary.csv`, `novelty2_hitl_D_vs_others.csv` | `novelty2_hitl_mean_of_3_seeds` |
| Short word lists (conformal) | `novelty3_conformal_word_lists.csv` | `novelty3_conformal_word_lists` |
| All quoted numbers | `key_numbers.csv` | |
| Final app model on the unknown test signs | `final_app_model_on_unknown_test_signs.csv` (in `2_supporting_results/`) | |

Figures are PNG (300 dpi) and PDF. Use the PDF in the thesis.

## Run the app (Windows)

On this computer the environment is already installed:

```powershell
cd 3_live_app
.venv\Scripts\python live_app.py
```

On another computer, or if the folder is moved, delete `3_live_app/.venv` and install again (Python 3.11 or 3.12):

```powershell
cd 3_live_app
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python selftest.py
.venv\Scripts\python live_app.py
```

## Rebuild the novel tables and figures (no training)

`cd 4_training`, then `python make_final_results.py`. The first run unpacks `data.zip`.

## Important

- **Do not use the policy numbers printed in the training notebook.** They used the `knn` unknown-sign score, chosen without the
  ST-GCN veto. The final policy uses `energy`, chosen by the same rule with the veto on. `1_novel_results/` has the corrected numbers.
- To run the notebook in Colab, upload `4_training` to My Drive as `Drive_upload_12_25` (or edit `PROJECT` in the first cell).
  Finished folds, models and HITL conditions are skipped.
- The dataset has recordings of real people. Check the SSL400 licence before sharing `data.zip`.
