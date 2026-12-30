# Analysis scripts (feasibility study)

One-off scripts used during the feasibility study. They are kept so the numbers in
[../docs/PROJECT_NOTES.md](../docs/PROJECT_NOTES.md) can be reproduced; the app does not use them.
All need the datasets in the repo root (not included in git). Run from the repo root, e.g.
`python analysis/scan.py "Dataset - MP - CSV"`.

| Script | What it produced |
|---|---|
| `scan.py <csv_root>` | CSV structure, frames per clip, samples per class, duplicates, low-visibility frames |
| `dups.py <csv_root>` | Exact duplicate files (incl. across classes) and class counts per sample threshold |
| `baseline.py <csv_root>` | First baseline on the original CSVs (pose only): ExtraTrees / LogReg, 5-fold CV |
| `probe.py <videos> <csv_root>` | Video format check (resolution, fps, codec, frame counts vs CSV rows) |
| `handtest.py <videos> <mp_models>` | MediaPipe hand-detection rate on 120 videos (full frame vs upper-body crop) |
| `baseline2.py <csv_root> <landmarks>` | Baseline: old CSV vs video pose vs video pose + hands |
| `vocab.py` | Per-sign stats used to pick the vocabulary (-> `vocabulary_candidates.csv`) |
| `trainbench.py <landmarks>` | Training-speed benchmark (BiGRU / Transformer seconds per epoch) |
