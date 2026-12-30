#!/usr/bin/env python3
"""Calibrate the accept / verify / unknown policy (policy.py) for a trained BiGRU. No training.

Needs
  --cv-dir     the 5-fold CV run of the SAME training recipe as the final model
               (fold_k/model.pt + fold_of_clip.npy + config.json, made by the Colab notebooks)
  --clips      that run's clip list (drive_upload/data/clips.csv)
  --landmarks  the FULL landmark set, all 383 signs (the signs outside vocabulary.json are the
               "unknown signs"; unzip "Dataset - Landmarks.zip")
  --model      the final model the app will use (default runs/final_83signs/model.pt)

  python calibrate_policy.py --cv-dir ".../results/cv5_e80_seed0/BiGRU" \
      --clips ".../data/clips.csv" --landmarks "Dataset - Landmarks"

What it does
  1. Runs every fold model on its held-out known-sign clips and on all unknown-sign clips. A fold
     model never saw its held-out clips, and no model saw any unknown sign.
  2. Splits the unknown signs into two halves BY SIGN. Half A picks the unknown-score method
     (softmax / energy / centre / knn); half B is only used to report results.
  3. Cross-fitted evaluation: each fold is scored with a temperature and thresholds learned on the
     OTHER folds, so the reported rates are not tuned on the clips they are measured on.
  4. Final policy from all folds: temperature; unknown threshold that keeps --known-pass of the
     known signs; accept threshold whose auto-accepted error is <= --target-risk (90 % upper
     bound). Sign centres (and the embedding bank for knn) come from the final model.
     Writes policy.json + policy_data.npz next to the model, plus policy_report.json (all numbers
     for the thesis) and policy_methods.csv (unknown-score method comparison).
Assumption: thresholds learned with the fold models transfer to the final model, which is trained
with the same recipe on all clips (the same assumption as for the temperature).
"""
import argparse
import csv
import hashlib
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from features import FEAT_DIM, prepare_clip
from policy import UNKNOWN_METHODS, accept_threshold, class_centres, fit_temperature, softmax, unknown_scores
from train import SignGRU

HERE = os.path.dirname(os.path.abspath(__file__))


def sha1(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def load_model(path, n_classes):
    ck = torch.load(path, map_location="cpu")
    m = SignGRU(n_classes, ck.get("feat_dim", FEAT_DIM), head=ck.get("head", "linear"))
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


@torch.no_grad()
def run_model(m, X, batch=512):
    """-> logits (N, C) float64, embeddings (N, D)"""
    L, E = [], []
    for i in range(0, len(X), batch):
        e = m.embed(torch.from_numpy(X[i:i + batch]))
        L.append(m.head(e).numpy()); E.append(e.numpy())
    return np.concatenate(L).astype(np.float64), np.concatenate(E)


def load_clip(path):
    d = np.load(path)
    return d["pose"], d["left_hand"], d["right_hand"]


def routes(score, conf, thr_u, thr_a):
    """0 = accept, 1 = verify, 2 = unknown (same order of checks as Policy.decide)"""
    r = np.where(conf >= thr_a, 0, 1)
    if thr_u is not None:
        r[score < thr_u] = 2
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv-dir", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--model", default=os.path.join(HERE, "runs", "final_83signs", "model.pt"))
    ap.add_argument("--vocab", default=os.path.join(HERE, "vocabulary.json"))
    ap.add_argument("--target-risk", type=float, default=0.05, help="max error rate among auto-accepted signs")
    ap.add_argument("--known-pass", type=float, default=0.95,
                    help="fraction of known signs that must pass the unknown check")
    ap.add_argument("--delta", type=float, default=0.10, help="1 - confidence of the risk upper bound")
    ap.add_argument("--method", choices=UNKNOWN_METHODS, help="force an unknown-score method")
    ap.add_argument("--seed", type=int, default=0, help="seed of the unknown-sign half A / half B split")
    ap.add_argument("--out", help="policy file (default: policy.json next to the model)")
    a = ap.parse_args()
    t0 = time.time()
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.model)), "policy.json")
    out_dir = os.path.dirname(os.path.abspath(out))

    # ---------------------------------------------------------------- data
    cv_cfg = json.load(open(os.path.join(a.cv_dir, "config.json")))
    classes = cv_cfg["classes"]
    C = len(classes)
    final_m, ck = load_model(a.model, C)
    if ck["classes"] != classes:
        raise SystemExit("the final model and the CV run have different sign lists")
    if cv_cfg.get("model", "BiGRU") != "BiGRU":
        raise SystemExit("calibrate_policy.py is for the deployed BiGRU")
    aug_cv = {"camera": bool(cv_cfg.get("camera_aug", False)), "jitter": float(cv_cfg.get("jitter", 0.003))}
    aug_final = ck.get("augmentation", {"camera": False, "jitter": 0.003})
    if aug_cv != aug_final:
        print(f"WARNING: the CV run used augmentation {aug_cv} but the final model {aug_final}. "
              "Thresholds may not transfer; use a CV run of the same recipe.")
    fold_of = np.load(os.path.join(a.cv_dir, "fold_of_clip.npy"))
    rows = list(csv.DictReader(open(a.clips, encoding="utf-8")))
    if len(rows) != len(fold_of):
        raise SystemExit(f"{a.clips} has {len(rows)} clips but the CV run has {len(fold_of)}")
    ci = {c: i for i, c in enumerate(classes)}
    y = np.array([ci[r["label"]] for r in rows])
    Xk = np.stack([prepare_clip(*load_clip(os.path.join(a.landmarks, r["npz"]))) for r in rows])

    vocab = json.load(open(a.vocab, encoding="utf-8"))
    in_vocab = set(vocab["signs"]) | set(vocab.get("merge", {}))
    known_hash, unk = set(), []
    for dp, _, fns in os.walk(a.landmarks):
        for f in sorted(fns):
            if not f.endswith(".npz"):
                continue
            sign = os.path.basename(dp)
            clip = load_clip(os.path.join(dp, f))
            h = hashlib.md5(clip[0].tobytes()).hexdigest()
            if sign in in_vocab:
                known_hash.add(h)
            else:
                unk.append((sign, h, clip))
    n_found = len(unk)
    unk = [u for u in unk if u[1] not in known_hash]     # same recording filed under a known sign
    if not unk:
        raise SystemExit(f"no unknown-sign clips under {a.landmarks} - it must hold ALL signs, not only the 83")
    u_sign = np.array([u[0] for u in unk])
    Xu = np.stack([prepare_clip(*u[2]) for u in unk])
    signs = np.array(sorted(set(u_sign)))
    half_a = set(signs[np.random.default_rng(a.seed).permutation(len(signs))[:len(signs) // 2]])
    is_a = np.isin(u_sign, list(half_a))
    print(f"known: {len(Xk)} clips, {C} signs | unknown: {len(Xu)} clips, {len(signs)} signs "
          f"({n_found - len(unk)} dropped as identical to a known-sign recording) | "
          f"half A {is_a.sum()} clips, half B {(~is_a).sum()} clips")

    # ---------------------------------------------------------------- fold models
    ks = sorted(set(fold_of.tolist()))
    folds = {}
    for k in ks:
        m, _ = load_model(os.path.join(a.cv_dir, f"fold_{k}", "model.pt"), C)
        tr, ho = fold_of != k, fold_of == k
        _, e_tr = run_model(m, Xk[tr])
        l_ho, e_ho = run_model(m, Xk[ho])
        l_u, e_u = run_model(m, Xu)
        folds[k] = {"ho": np.where(ho)[0], "L": l_ho, "E": e_ho, "Lu": l_u, "Eu": e_u,
                    "centres": class_centres(e_tr, y[tr], C), "bank": e_tr}
        print(f"  fold {k}: held-out accuracy {(l_ho.argmax(1) == y[ho]).mean():.4f}")

    def fold_view(k, temp):
        f = folds[k]
        return {"sk": unknown_scores(f["L"], f["E"], temp, f["centres"], f["bank"]),
                "su": unknown_scores(f["Lu"], f["Eu"], temp, f["centres"], f["bank"]),
                "pk": softmax(f["L"] / temp), "pu": softmax(f["Lu"] / temp), "y": y[f["ho"]]}

    L_all = np.concatenate([folds[k]["L"] for k in ks])
    y_all = np.concatenate([y[folds[k]["ho"]] for k in ks])
    T_all = fit_temperature(L_all, y_all)
    T_cross = {k: fit_temperature(np.concatenate([folds[j]["L"] for j in ks if j != k]),
                                  np.concatenate([y[folds[j]["ho"]] for j in ks if j != k])) for k in ks}
    print(f"temperature {T_all:.3f} (per fold, cross-fitted: {', '.join(f'{t:.3f}' for t in T_cross.values())})")

    # ---------------------------------------------------------------- 1. which unknown score
    V = {k: fold_view(k, T_all) for k in ks}
    method_rows = []
    for meth in UNKNOWN_METHODS:
        if meth not in V[ks[0]]["sk"]:
            continue
        sk = np.concatenate([V[k]["sk"][meth] for k in ks])
        su = np.concatenate([V[k]["su"][meth] for k in ks])
        ua = np.concatenate([is_a] * len(ks))
        thr = np.quantile(sk, 1 - a.known_pass)
        row = {"method": meth}
        for name, sel in (("A", ua), ("B", ~ua)):
            lab = np.r_[np.ones(len(sk)), np.zeros(sel.sum())]
            row[f"AUROC half {name}"] = float(roc_auc_score(lab, np.r_[sk, su[sel]]))
            row[f"unknown caught half {name}"] = float((su[sel] < thr).mean())
        method_rows.append(row)
    # ---------------------------------------------------------------- 2. cross-fitted evaluation
    # Each fold k is routed with a temperature and thresholds learned on the other folds only.
    methods = [r["method"] for r in method_rows]
    W = {k: {j: fold_view(j, T_cross[k]) for j in ks} for k in ks}

    def evaluate(meth):
        """meth=None: baseline without unknown check. -> tallies for known clips and unknown halves A/B."""
        kt = np.zeros(6)                         # n, accepted, accepted wrong, flagged unknown, asked, asked & true in top5
        ut = {"A": np.zeros(4), "B": np.zeros(4)}  # n, accepted, verify, flagged unknown
        for k in ks:
            others = [j for j in ks if j != k]
            p_o = np.concatenate([W[k][j]["pk"] for j in others])
            y_o = np.concatenate([W[k][j]["y"] for j in others])
            conf_o, corr_o = p_o.max(1), p_o.argmax(1) == y_o
            if meth is None:
                tu, keep = None, np.ones(len(conf_o), bool)
            else:
                s_o = np.concatenate([W[k][j]["sk"][meth] for j in others])
                tu = float(np.quantile(s_o, 1 - a.known_pass))
                keep = s_o >= tu
            ta = accept_threshold(conf_o[keep], corr_o[keep], a.target_risk, a.delta)
            w = W[k][k]
            conf, corr = w["pk"].max(1), w["pk"].argmax(1) == w["y"]
            in5 = (np.argsort(-w["pk"], 1)[:, :5] == w["y"][:, None]).any(1)
            r = routes(None if meth is None else w["sk"][meth], conf, tu, ta)
            kt += [len(r), (r == 0).sum(), ((r == 0) & ~corr).sum(), (r == 2).sum(), (r != 0).sum(), ((r != 0) & in5).sum()]
            for half, sel in (("A", is_a), ("B", ~is_a)):
                ru = routes(None if meth is None else w["su"][meth][sel], w["pu"][sel].max(1), tu, ta)
                ut[half] += [len(ru), (ru == 0).sum(), (ru == 1).sum(), (ru == 2).sum()]
        return kt, ut

    def summary(kt, ut):
        n, acc, acc_wrong, flag, asked, asked_in5 = kt
        un, uacc, uver, uflag = ut["B"]
        s = {"known signs: auto-accepted": acc / n, "known signs: error among auto-accepted": acc_wrong / max(acc, 1),
             "known signs: sent to the user (verify or unknown)": asked / n,
             "known signs: flagged as unknown": flag / n,
             "known signs: true sign among the 5 chips when asked": asked_in5 / max(asked, 1),
             "unknown signs (half B): auto-accepted as a wrong word": uacc / un,
             "unknown signs (half B): flagged as unknown": uflag / un,
             "unknown signs (half B): sent to verify": uver / un}
        for share in (0.1, 0.2):
            ka, kw, ur = acc / n, acc_wrong / n, uacc / un
            s[f"error among auto-accepted if {share:.0%} of signs are unknown"] = (
                ((1 - share) * kw + share * ur) / max((1 - share) * ka + share * ur, 1e-12))
        return s

    results = {m_: evaluate(m_) for m_ in methods}
    for row in method_rows:
        kt, ut = results[row["method"]]
        row["unknown auto-accepted half A"] = float(ut["A"][1] / ut["A"][0])
        row["unknown auto-accepted half B"] = float(ut["B"][1] / ut["B"][0])
        row["known auto-accepted"] = float(kt[1] / kt[0])
    # the goal is to stop unknown signs being auto-accepted: choose on half A, report on half B
    method = a.method or min(method_rows, key=lambda r: (r["unknown auto-accepted half A"], -r["known auto-accepted"]))["method"]
    print(f"\nunknown-score methods (chosen on half A = fewest unknown signs auto-accepted; "
          f"{a.known_pass:.0%} of known signs pass the check):")
    print(f"  {'method':8s} {'AUROC A':>8s} {'AUROC B':>8s} {'unknown auto-acc. A':>20s} {'B':>7s} {'known auto-acc.':>16s}")
    for r in method_rows:
        print(f"  {r['method']:8s} {r['AUROC half A']:8.3f} {r['AUROC half B']:8.3f} "
              f"{r['unknown auto-accepted half A']:20.1%} {r['unknown auto-accepted half B']:7.1%} "
              f"{r['known auto-accepted']:16.1%}{'   <- chosen' if r['method'] == method else ''}")

    evaluation = {f"policy ({method} unknown check + accept threshold)": summary(*results[method]),
                  "baseline (accept threshold only)": summary(*evaluate(None))}
    print("\ncross-fitted evaluation (temperature and thresholds from the other folds; unknown signs = half B):")
    for name, s in evaluation.items():
        print(f"  {name}")
        for key, v in s.items():
            print(f"    {key:62s} {v:7.1%}")

    # ---------------------------------------------------------------- 3. final policy
    s_all = np.concatenate([V[k]["sk"][method] for k in ks])
    p_all = np.concatenate([V[k]["pk"] for k in ks])
    conf_all, corr_all = p_all.max(1), p_all.argmax(1) == y_all
    thr_u = float(np.quantile(s_all, 1 - a.known_pass))
    keep = s_all >= thr_u
    thr_a = accept_threshold(conf_all[keep], corr_all[keep], a.target_risk, a.delta)
    _, e_final = run_model(final_m, Xk)
    data = {"classes": np.array(classes), "centres": class_centres(e_final, y, C).astype(np.float32)}
    if method == "knn":
        data["bank"] = e_final.astype(np.float32)
    data_file = os.path.splitext(os.path.basename(out))[0] + "_data.npz"
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, data_file), **data)
    policy = {
        "version": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_file": os.path.basename(a.model), "model_sha1": sha1(a.model), "data_file": data_file,
        "temperature": T_all, "target_risk": a.target_risk, "known_pass": a.known_pass,
        "unknown": {"method": method, "threshold": thr_u},
        "accept": {"threshold": thr_a, "risk_upper_bound_confidence": 1 - a.delta},
        "verify_top_k": 5,
        "calibrated_on": {"cv_dir": os.path.abspath(a.cv_dir), "known_clips": int(len(Xk)),
                          "unknown_clips": int(len(Xu)), "unknown_signs": int(len(signs)),
                          "augmentation_cv": aug_cv, "augmentation_final": aug_final},
    }
    json.dump(policy, open(out, "w", encoding="utf-8"), indent=1)
    report = {"policy": policy, "temperature_per_fold": T_cross, "unknown_methods": method_rows,
              "cross_fitted_evaluation": evaluation,
              "unknown_signs_half_A": sorted(half_a), "unknown_signs_half_B": sorted(set(signs) - half_a)}
    base = os.path.splitext(out)[0]
    json.dump(report, open(base + "_report.json", "w", encoding="utf-8"), indent=1, default=float)
    with open(base + "_methods.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, method_rows[0].keys()); wr.writeheader(); wr.writerows(method_rows)
    print(f"\nfinal policy: temperature {T_all:.3f} | unknown if {method} score < {thr_u:.4f} | "
          f"accept if confidence >= {thr_a:.3f}")
    print(f"wrote {out}, {data_file}, {os.path.basename(base)}_report.json, {os.path.basename(base)}_methods.csv "
          f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
