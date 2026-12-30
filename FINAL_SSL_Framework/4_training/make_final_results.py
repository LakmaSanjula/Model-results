#!/usr/bin/env python3
"""Rebuilds every table and figure in ../1_novel_results from the saved 5-fold and HITL results.
No training, no GPU, about 1 minute.

    pip install numpy pandas scipy scikit-learn matplotlib torch
    python make_final_results.py

Why this script exists: the notebook chose the unknown-sign score WITHOUT the ST-GCN veto (-> knn), but
the app runs WITH it. Here the same rule (fewest 'stream' unknown signs auto-accepted; the 'test' signs
are never used for the choice) is applied with the veto on (-> energy). Everything is cross-fitted.
"""
import json, os, sys, zipfile
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "code"))
import matplotlib
matplotlib.use("Agg")
import warnings
warnings.filterwarnings("ignore", message="FigureCanvasAgg")
import pandas as pd
import framework as FW, report as RP

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data")
if not os.path.exists(os.path.join(DATA, "clips.csv")):
    print("unpacking data.zip ->", DATA)
    zipfile.ZipFile(os.path.join(HERE, "data.zip")).extractall(DATA)
RES = os.path.join(HERE, "results", "cv5_e80_seed0_cam")
OUT = os.path.join(HERE, "..", "1_novel_results")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
SUP = os.path.join(HERE, "..", "2_supporting_results", "recognition_5fold", "tables")
CHIPS = {"method": "clustered", "alpha": 0.02}
RP.setup_style(FIG)

V = FW.load_views(RES, ["BiGRU", "BiGRU-OE", "ST-GCN"], DATA)
veto = V["ST-GCN"]
chosen = {"BiGRU": FW.choose_method(V["BiGRU"], veto), "BiGRU-OE": FW.choose_method(V["BiGRU-OE"], veto),
          "ST-GCN": FW.choose_method(veto)}
print("unknown-sign score chosen on the stream signs:", chosen)

# 1. main novelty table: what each part adds
steps = [("BiGRU (baseline)", "BiGRU", False, False),
         ("BiGRU-OE (+ unknown-sign training)", "BiGRU-OE", False, False),
         ("BiGRU-OE + unknown check", "BiGRU-OE", True, False),
         ("BiGRU-OE + ST-GCN veto", "BiGRU-OE", False, True),
         ("BiGRU-OE + check + veto (proposed)", "BiGRU-OE", True, True)]
ab, _ = FW.policy_comparison(V, chosen, steps, CHIPS)
ab.to_csv(f"{TAB}/novelty1_unknown_sign_ablation.csv", index=False)
FW.fig_policy(ab, name="novelty1_unknown_sign_ablation")

# 2. all routing policies
pt, thr = FW.policy_comparison(V, chosen, FW.DEFAULT_CONFIGS, CHIPS)
pt.to_csv(f"{TAB}/policy_comparison.csv", index=False)
json.dump(thr, open(f"{TAB}/policy_thresholds_per_fold.json", "w"), indent=1, default=float)

# 3. unknown-sign scores, with and without the veto
um = FW.unknown_method_table(V).rename(columns={"chosen (on stream signs)": "chosen without veto"})
um["chosen for the final policy"] = [m == chosen[r] for r, m in zip(um.run, um.method)]
for g in ("stream", "test"):
    um[f"unknown ({g}): auto-accepted, with veto"] = [
        float("nan") if r == "ST-GCN" else
        FW.evaluate_policy(V[r], None if m.startswith("none") else m, veto)[0][f"unknown ({g}): auto-accepted as a wrong word"]
        for r, m in zip(um.run, um.method)]
um.to_csv(f"{TAB}/novelty1_unknown_score_methods.csv", index=False)
FW.fig_unknown_scores(V, chosen, name="novelty1_unknown_score_distributions")

# 4. human-in-the-loop, 3 seeds
rows = []
for s in (0, 1, 2):
    for c in "ABCDE":
        for r in json.load(open(f"{RES}/hitl/seed_{s}/condition_{c}.json")):
            rows.append({**r, "seed": s})
H = pd.DataFrame(rows)
assert len(H) == 75
H.to_csv(f"{TAB}/novelty2_hitl_rounds_all_seeds.csv", index=False)
num = [c for c in H.select_dtypes("number").columns if c not in ("round", "seed")]
FW.fig_hitl(H.groupby(["condition", "label", "round"], as_index=False)[num].mean(), name="novelty2_hitl_mean_of_3_seeds")
cols = ["known top-1", "known auto-accepted", "known error among auto-accepted", "unknown auto-accepted",
        "error among auto-accepted, 20% unknown", "cumulative user questions", "negative flips (right -> wrong)"]
last = H[H["round"] == 4]
su = last.groupby("label")[cols].agg(["mean", "std", "min", "max"])
su.columns = [f"{a} | {b}" for a, b in su.columns]
su.to_csv(f"{TAB}/novelty2_hitl_final_round_summary.csv")
d = []
for o in "ABCE":
    for c in cols:
        x = [float(last[(last.seed == s) & (last.condition == "D")][c].iloc[0]
                   - last[(last.seed == s) & (last.condition == o)][c].iloc[0]) for s in (0, 1, 2)]
        d.append({"comparison": f"D - {o}", "metric": c, "mean": sum(x) / 3, "min": min(x), "max": max(x),
                  "same sign in all seeds": all(v > 0 for v in x) or all(v < 0 for v in x)})
pd.DataFrame(d).to_csv(f"{TAB}/novelty2_hitl_D_vs_others.csv", index=False)

# 5. key numbers
mw = pd.read_csv(f"{SUP}/metrics_summary.csv", index_col=0)
kn = FW.key_numbers(mw, um.rename(columns={"chosen for the final policy": "chosen (on stream signs)"}),
                    pd.read_csv(f"{TAB}/novelty3_conformal_word_lists.csv"), pt, H, main="BiGRU-OE", alpha=0.02)
kn.to_csv(f"{TAB}/key_numbers.csv", index=False)
print(ab.set_index("configuration")[["known: auto-accepted", "known: error among auto-accepted",
      "unknown (test): auto-accepted as a wrong word", "error among auto-accepted, 20% unknown"]].round(3).to_string())
print(su[[c for c in su if c.endswith("mean")]].round(3).to_string())
