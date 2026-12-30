"""The uncertainty-aware human-in-the-loop framework, evaluated on the saved CV runs (experiment.run_cv).

  1. Unknown-sign rejection      which familiarity score (softmax / energy / centre / knn) and how well
                                 it separates the 83 known signs from 299 signs the model never learned
  2. Conformal candidate sets    the chips shown when the user is asked: fixed top-5 vs split-conformal
                                 sets (marginal, class-wise, clustered; LAC score)
  3. Routing policy comparison   accept threshold only -> + unknown check -> + ST-GCN veto, for the
                                 plain BiGRU and the outlier-exposure BiGRU-OE
  4. App export                  policy v2 (policy.json + policy_data.npz) for the final models
  5. HITL simulation             a stream of signs with user feedback and retraining, conditions A-E

Everything in 1-3 is CROSS-FITTED over the CV folds: fold k is scored with a temperature, thresholds
and conformal quantiles learned only on the other folds' held-out predictions. Unknown signs are
split by sign (data/unknown_groups.json): 'train_outliers' (seen by outlier exposure in training),
'stream' (chooses the unknown-score method; HITL stream), 'test' (only for reporting).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import experiment as E
import report as RP
from features import prepare_clip
from policy import (MIN_CHIPS, UNKNOWN_METHODS, accept_threshold, chips, class_centres, conformal_sets,
                    fit_conformal, fit_temperature, logsumexp, softmax, unknown_scores)
from stgcn_hands import graph_features

KNOWN_PASS, TARGET_RISK, DELTA = 0.95, 0.05, 0.10   # 95 % of known signs pass the unknown check;
SHARES = (0.1, 0.2)                                  # <= 5 % error among auto-accepted (90 % upper bound)
GROUPS = ("stream", "test")
MAX_CHIPS = 5


def sha1(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


# ================================================================== loading
class RunView:
    """Out-of-fold outputs of one CV run (results_root/<run>/fold_k/oof.npz), ready for cross-fitting."""

    def __init__(self, results_root, run, y_full, unknown_group):
        d = os.path.join(results_root, run)
        self.name, self.cfg = run, json.load(open(os.path.join(d, "config.json")))
        self.classes = self.cfg["classes"]
        self.C = len(self.classes)
        self.ugroup = np.asarray(unknown_group)
        self.f = {}
        for k in range(1, self.cfg["folds"] + 1):
            p = os.path.join(d, f"fold_{k}")
            if not os.path.exists(os.path.join(p, "DONE")):
                continue
            z = np.load(os.path.join(p, "oof.npz"))
            if "L" not in z.files or "Lu" not in z.files:
                raise SystemExit(f"{p}: made by an older experiment.py (no logits / unknown-sign outputs). "
                                 "Re-run it with this folder's code.")
            emb_tr = z["emb_tr"].astype(np.float32)
            cen = class_centres(emb_tr, y_full[z["idx_tr"]], self.C)
            sk = unknown_scores(z["L"], z["emb"], 1.0, cen, emb_tr)        # centre / knn do not depend on T
            su = unknown_scores(z["Lu"], z["emb_u"].astype(np.float32), 1.0, cen, emb_tr)
            self.f[k] = {"L": z["L"].astype(np.float64), "y": z["y"], "idx": z["idx"],
                         "Lu": z["Lu"].astype(np.float64),
                         "es_k": {m: sk[m] for m in ("centre", "knn") if m in sk},
                         "es_u": {m: su[m] for m in ("centre", "knn") if m in su}}
        if not self.f:
            raise SystemExit(f"{run}: no finished folds in {d}")
        self.ks = sorted(self.f)
        L, y = self.cat("L"), self.cat("y")
        self.T_all = fit_temperature(L, y)
        self.T_cross = {k: (fit_temperature(self.cat("L", self.others(k)), self.cat("y", self.others(k)))
                            if len(self.ks) > 1 else self.T_all) for k in self.ks}
        self.methods = [m for m in UNKNOWN_METHODS if m in ("softmax", "energy") or m in self.f[self.ks[0]]["es_k"]]

    def others(self, k):
        return [j for j in self.ks if j != k] or [k]

    def cat(self, key, ks=None):
        return np.concatenate([self.f[j][key] for j in (ks or self.ks)])

    def probs(self, k, T):
        return softmax(self.f[k]["L"] / T), softmax(self.f[k]["Lu"] / T)

    def scores(self, k, method, T):
        """(known held-out scores, unknown-clip scores) of fold k's model; higher = more familiar."""
        f = self.f[k]
        if method in f["es_k"]:
            return f["es_k"][method], f["es_u"][method]
        if method == "softmax":
            return softmax(f["L"] / T).max(1), softmax(f["Lu"] / T).max(1)
        if method == "energy":
            return T * logsumexp(f["L"] / T), T * logsumexp(f["Lu"] / T)
        raise ValueError(method)

    def agree(self, veto, k):
        """Top-1 agreement with the veto run on fold k: (known held-out, unknown clips)."""
        a, b = self.f[k], veto.f[k]
        assert (a["idx"] == b["idx"]).all(), "the veto run used different folds"
        return a["L"].argmax(1) == b["L"].argmax(1), a["Lu"].argmax(1) == b["Lu"].argmax(1)


def load_views(results_root, runs, data_dir):
    _, meta, classes = E.load_clips(data_dir)
    ci = {c: i for i, c in enumerate(classes)}
    y_full = np.array([ci[r["label"]] for r in meta])
    _, umeta = E.load_unknown(data_dir)
    group = [r["group"] for r in umeta]
    views = {}
    for r in runs:
        if os.path.exists(os.path.join(results_root, r, "config.json")):
            views[r] = RunView(results_root, r, y_full, group)
            print(f"{r}: folds {views[r].ks}, temperature {views[r].T_all:.3f}")
        else:
            print(f"{r}: no results yet - skipped")
    return views


# ================================================================== routing
def routes(conf, score=None, agree=None, tu=None, ta=1.01):
    """0 = accept, 1 = verify, 2 = unknown (the order of checks of policy.Policy.decide)."""
    r = np.where(conf >= ta, 0, 1)
    if agree is not None:
        r[~agree] = 1                    # veto: the two models disagree -> never auto-accepted
    if tu is not None:
        r[score < tu] = 2
    return r


def open_set_error(ka, kw, ua, share):
    """Error among auto-accepted signs when a fraction `share` of the signs are unknown signs.
    ka / kw: fraction of known signs auto-accepted / auto-accepted wrongly; ua: fraction of unknown
    signs auto-accepted (always a wrong word). NaN if nothing is auto-accepted."""
    den = (1 - share) * ka + share * ua
    return ((1 - share) * kw + share * ua) / den if den > 0 else float("nan")


def evaluate_policy(v, method=None, veto=None, chips_cfg=None, known_pass=KNOWN_PASS,
                    target_risk=TARGET_RISK, delta=DELTA):
    """Cross-fitted routing of every known held-out clip and every unknown clip.
    method None = no unknown check; veto = RunView of the second model (top-1 must agree to
    auto-accept); chips_cfg = {"method", "alpha"} conformal chips (else top-5)."""
    kt = dict.fromkeys(["n", "acc", "acc_wrong", "flag", "asked", "hit5", "hitc", "shown", "vetoed"], 0)
    ut = {g: dict.fromkeys(["n", "acc", "verify", "flag"], 0) for g in GROUPS}
    thr = []
    for k in v.ks:
        T, oth = v.T_cross[k], v.others(k)
        p_o = np.concatenate([v.probs(j, T)[0] for j in oth]); y_o = v.cat("y", oth)
        conf_o, corr_o = p_o.max(1), p_o.argmax(1) == y_o
        ag_o = np.concatenate([v.agree(veto, j)[0] for j in oth]) if veto else np.ones(len(y_o), bool)
        tu, keep = None, np.ones(len(y_o), bool)
        if method:
            s_o = np.concatenate([v.scores(j, method, T)[0] for j in oth])
            tu = float(np.quantile(s_o, 1 - known_pass)); keep = s_o >= tu
        ta = accept_threshold(conf_o[keep & ag_o], corr_o[keep & ag_o], target_risk, delta)
        thr.append({"fold": k, "temperature": T, "unknown_threshold": tu, "accept_threshold": ta})
        qhat = fit_conformal(p_o, y_o, chips_cfg["alpha"], v.C, chips_cfg["method"])["qhat"] if chips_cfg else None
        pk, pu = v.probs(k, T); yk = v.f[k]["y"]
        sk, su = v.scores(k, method, T) if method else (None, None)
        ag_k, ag_u = v.agree(veto, k) if veto else (None, None)
        r = routes(pk.max(1), sk, ag_k, tu, ta)
        corr = pk.argmax(1) == yk
        asked = np.where(r != 0)[0]
        kt["n"] += len(r); kt["acc"] += (r == 0).sum(); kt["acc_wrong"] += ((r == 0) & ~corr).sum()
        kt["flag"] += (r == 2).sum(); kt["asked"] += len(asked)
        kt["hit5"] += (np.argsort(-pk[asked], 1)[:, :5] == yk[asked, None]).any(1).sum()
        if veto:
            kt["vetoed"] += ((pk.max(1) >= ta) & ~ag_k & (r != 2)).sum()
        if qhat is not None:
            S = conformal_sets(pk[asked], qhat)
            for i, j in enumerate(asked):
                c = chips(pk[j], S[i], MIN_CHIPS, MAX_CHIPS)
                kt["hitc"] += int(yk[j] in c); kt["shown"] += len(c)
        else:
            kt["hitc"] = kt["hit5"]; kt["shown"] += 5 * len(asked)
        for g in GROUPS:
            sel = v.ugroup == g
            ru = routes(pu[sel].max(1), su[sel] if method else None, ag_u[sel] if veto else None, tu, ta)
            ut[g]["n"] += len(ru); ut[g]["acc"] += (ru == 0).sum()
            ut[g]["verify"] += (ru == 1).sum(); ut[g]["flag"] += (ru == 2).sum()
    return summarise(kt, ut), thr


def summarise(kt, ut):
    n = max(kt["n"], 1)
    asked = max(kt["asked"], 1)
    s = {"known: auto-accepted": kt["acc"] / n,
         "known: error among auto-accepted": kt["acc_wrong"] / kt["acc"] if kt["acc"] else float("nan"),
         "known: sent to the user": kt["asked"] / n,
         "known: flagged unknown": kt["flag"] / n,
         "known: auto-accept blocked by the veto": kt["vetoed"] / n,
         "known asked: true sign among top-5": kt["hit5"] / asked,
         "known asked: true sign among chips": kt["hitc"] / asked,
         "known asked: chips shown (mean)": kt["shown"] / asked}
    for g in GROUPS:
        un = max(ut[g]["n"], 1)
        s[f"unknown ({g}): auto-accepted as a wrong word"] = ut[g]["acc"] / un
        s[f"unknown ({g}): flagged unknown"] = ut[g]["flag"] / un
        s[f"unknown ({g}): sent to verify"] = ut[g]["verify"] / un
    ka, kw = kt["acc"] / n, kt["acc_wrong"] / n
    ua = s["unknown (test): auto-accepted as a wrong word"]
    for share in SHARES:
        s[f"error among auto-accepted, {share:.0%} unknown"] = open_set_error(ka, kw, ua, share)
    s["user questions per 100 signs, 20% unknown"] = 100 * (0.8 * kt["asked"] / n + 0.2 * (1 - ua))
    return s


def choose_method(v, veto=None):
    """Unknown-score method with the fewest 'stream' unknown signs auto-accepted (ties: more known
    signs auto-accepted). The 'test' unknown signs are never used for this choice."""
    best = None
    for m in v.methods:
        s, _ = evaluate_policy(v, m, veto)
        key = (round(s["unknown (stream): auto-accepted as a wrong word"], 6), -s["known: auto-accepted"])
        if best is None or key < best[0]:
            best = (key, m)
    return best[1]


# ================================================================== 1. unknown-sign rejection
def unknown_method_table(views):
    rows = []
    for name, v in views.items():
        chosen = choose_method(v)
        for m in v.methods:
            row = {"run": name, "method": m}
            for g in GROUPS:
                au, fpr = [], []
                for k in v.ks:
                    sk, su = v.scores(k, m, v.T_cross[k])
                    su = su[v.ugroup == g]
                    au.append(roc_auc_score(np.r_[np.ones(len(sk)), np.zeros(len(su))], np.r_[sk, su]))
                    fpr.append((su >= np.quantile(sk, 1 - KNOWN_PASS)).mean())
                row[f"AUROC known vs unknown ({g})"] = float(np.mean(au))
                row[f"unknown passing the check at 95% known ({g})"] = float(np.mean(fpr))
            s, _ = evaluate_policy(v, m)
            row["known: auto-accepted"] = s["known: auto-accepted"]
            for g in GROUPS:
                row[f"unknown ({g}): auto-accepted"] = s[f"unknown ({g}): auto-accepted as a wrong word"]
            row["chosen (on stream signs)"] = m == chosen
            rows.append(row)
        s, _ = evaluate_policy(v, None)
        rows.append({"run": name, "method": "none (accept threshold only)",
                     "known: auto-accepted": s["known: auto-accepted"],
                     **{f"unknown ({g}): auto-accepted": s[f"unknown ({g}): auto-accepted as a wrong word"]
                        for g in GROUPS}, "chosen (on stream signs)": False})
    return pd.DataFrame(rows)


def fig_unknown_scores(views, chosen, name="N1_unknown_score_distributions"):
    """Small multiples: the chosen familiarity score of known held-out clips vs unknown test-sign
    clips, per run, with the threshold that lets 95 % of known signs pass."""
    runs = list(views)
    fig, ax = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 3.9), squeeze=False)
    for a, r in zip(ax[0], runs):
        v, m = views[r], chosen[r]
        sk, su, thr = [], [], []
        for k in v.ks:
            s1, s2 = v.scores(k, m, v.T_cross[k])
            sk.append(s1); su.append(s2[v.ugroup == "test"])
            thr.append(np.quantile(s1, 1 - KNOWN_PASS))
        sk, su = np.concatenate(sk), np.concatenate(su)
        auc = roc_auc_score(np.r_[np.ones(len(sk)), np.zeros(len(su))], np.r_[sk, su])
        bins = np.linspace(min(sk.min(), su.min()), max(sk.max(), su.max()), 40)
        a.hist(sk, bins, density=True, color=RP.color(r), alpha=0.85, label="known signs (held-out)")
        a.hist(su, bins, density=True, histtype="step", color=RP.INK, linewidth=1.5,
               label="unknown signs (test group)")
        t = float(np.mean(thr))
        a.axvline(t, color=RP.INK2, linestyle=(0, (6, 4)), linewidth=1.5,
                  label=f"threshold {t:.2f} (95 % of known signs pass)")
        a.set_title(f"{r} · {m} score · AUROC {auc:.3f}")
        a.set_xlabel(f"{m} score (higher = more like a known sign)")
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=1)
    ax[0, 0].set_ylabel("density")
    fig.tight_layout(); RP.save(fig, name)


# ================================================================== 2. conformal candidate sets
def conformal_table(v, alphas=(0.02, 0.05, 0.10), methods=("top5", "marginal", "classwise", "clustered")):
    """Cross-fitted conformal sets on known held-out clips (+ set size on unknown test signs).
    Returns (table, {(method, alpha): per-sign coverage})."""
    y_all = v.cat("y")
    rows, per_sign = [], {}
    for method in methods:
        for alpha in ([None] if method == "top5" else alphas):
            S_all, U_size, chips_hit, chips_n = [], [], [], []
            for k in v.ks:
                T, oth = v.T_cross[k], v.others(k)
                p_o = np.concatenate([v.probs(j, T)[0] for j in oth]); y_o = v.cat("y", oth)
                pk, pu = v.probs(k, T)
                pu = pu[v.ugroup == "test"]
                if method == "top5":
                    def topk(p):
                        S = np.zeros(p.shape, bool)
                        np.put_along_axis(S, np.argsort(-p, 1)[:, :5], True, 1)
                        return S
                    S, Su = topk(pk), topk(pu)
                else:
                    q = fit_conformal(p_o, y_o, alpha, v.C, method)["qhat"]
                    S, Su = conformal_sets(pk, q), conformal_sets(pu, q)
                yk = v.f[k]["y"]
                for i in range(len(yk)):
                    c = chips(pk[i], S[i], MIN_CHIPS, MAX_CHIPS)
                    chips_hit.append(yk[i] in c); chips_n.append(len(c))
                S_all.append(S); U_size.append(Su.sum(1))
            S = np.concatenate(S_all)
            cov = S[np.arange(len(y_all)), y_all]
            size = S.sum(1)
            single = size == 1
            cls_cov = np.array([cov[y_all == c].mean() for c in range(v.C)])
            target = None if alpha is None else 1 - alpha
            per_sign[(method, alpha)] = cls_cov
            rows.append({
                "run": v.name, "method": "fixed top-5" if method == "top5" else method,
                "alpha": alpha, "target coverage": target,
                "coverage": cov.mean(), "mean set size": size.mean(), "median set size": float(np.median(size)),
                "singleton sets": single.mean(),
                "accuracy of singletons": cov[single].mean() if single.any() else np.nan,
                "empty sets": (size == 0).mean(),
                "worst-sign coverage": cls_cov.min(),
                "signs below target": int((cls_cov < target).sum()) if target else np.nan,
                "CovGap (pp)": 100 * np.abs(cls_cov - target).mean() if target else np.nan,
                "chips shown (2-5)": np.mean(chips_n), "true sign among chips": np.mean(chips_hit),
                "mean set size, unknown test signs": np.concatenate(U_size).mean()})
    return pd.DataFrame(rows), per_sign


def fig_conformal(ct, per_sign, run, alpha=0.02, name="N2_conformal_sets"):
    """Coverage, set size and per-sign coverage of the candidate-set methods at one alpha."""
    order = [("fixed top-5", None), ("marginal", alpha), ("classwise", alpha), ("clustered", alpha)]
    keys = [("top5" if m == "fixed top-5" else m, a) for m, a in order]
    d = pd.concat([ct[(ct.method == m) & ((ct.alpha == a) if a is not None else ct.alpha.isna())] for m, a in order])
    labels = ["fixed top-5", "marginal", "class-wise", "clustered"]
    col = RP.color(run)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    lo = min(0.8, d.coverage.min() - 0.02)
    ax[0].set_ylim(lo, 1.0)
    for a, c, title in ((ax[0], "coverage", f"Coverage of the true sign (dashed = target {1 - alpha:.0%})"),
                        (ax[1], "mean set size", "Mean set size (words)")):
        b = a.bar(labels, d[c], 0.55, color=col)
        span = (1.0 - lo) if c == "coverage" else max(d[c].max(), 1e-9)
        for bar, val in zip(b, d[c]):
            txt = f"{val:.3f}" if c == "coverage" else f"{val:.2f}"
            x = bar.get_x() + bar.get_width() / 2
            if c == "coverage" and (val - lo) > 0.25 * span:       # tall bar: label inside, clear of the target line
                a.text(x, val - 0.04 * span, txt, ha="center", va="top", fontsize=8.5, color="#ffffff")
            else:
                a.text(x, val, txt, ha="center", va="bottom", fontsize=8.5, color=RP.INK)
        a.set_title(title, fontsize=10); a.grid(axis="x", visible=False)
    ax[1].margins(y=0.15)
    ax[0].axhline(1 - alpha, color=RP.INK2, linestyle=(0, (6, 4)), linewidth=1.5)
    rng = np.random.default_rng(0)
    for i, kk in enumerate(keys):
        cc = per_sign[kk]
        ax[2].scatter(i + rng.uniform(-0.18, 0.18, len(cc)), cc, s=18, color=col, alpha=0.7,
                      edgecolor=RP.SURFACE, linewidth=0.8)
    ax[2].axhline(1 - alpha, color=RP.INK2, linestyle=(0, (6, 4)), linewidth=1.5)
    ax[2].set_xticks(range(len(keys)))
    ax[2].set_xticklabels([f"{lab}\nworst sign {per_sign[kk].min():.2f}" for lab, kk in zip(labels, keys)])
    ax[2].set_ylabel("coverage of one sign")
    ax[2].set_title(f"Per-sign coverage (one dot = one sign; dashed = target {1 - alpha:.0%})", fontsize=10)
    ax[2].set_ylim(max(0, min(per_sign[k].min() for k in keys) - 0.1), 1.02); ax[2].grid(axis="x", visible=False)
    fig.suptitle(f"{run}: candidate sets at α = {alpha} (cross-fitted, LAC score, temperature-scaled)", y=1.02)
    fig.tight_layout(); RP.save(fig, name)


# ================================================================== 3. routing policy comparison
def policy_comparison(views, chosen, configs, chips_cfg=None):
    """configs: [(label, run, use_unknown_check, use_veto)] -> one row per configuration."""
    rows, thr = [], {}
    veto = views.get("ST-GCN")
    for label, run, unk, use_veto in configs:
        if run not in views or (use_veto and veto is None):
            print(f"skipped (missing run): {label}"); continue
        v = views[run]
        s, t = evaluate_policy(v, chosen[run] if unk else None, veto if use_veto else None, chips_cfg)
        rows.append({"configuration": label, "run": run,
                     "unknown check": chosen[run] if unk else "none", "veto": bool(use_veto), **s})
        thr[label] = t
    return pd.DataFrame(rows), thr


DEFAULT_CONFIGS = [
    ("BiGRU · accept threshold only", "BiGRU", False, False),
    ("BiGRU · + unknown check", "BiGRU", True, False),
    ("BiGRU · + unknown check + ST-GCN veto", "BiGRU", True, True),
    ("ST-GCN · + unknown check", "ST-GCN", True, False),
    ("BiGRU-OE · accept threshold only", "BiGRU-OE", False, False),
    ("BiGRU-OE · + unknown check", "BiGRU-OE", True, False),
    ("BiGRU-OE · + unknown check + ST-GCN veto (proposed)", "BiGRU-OE", True, True),
]


def fig_policy(pt, name="N3_policy_comparison"):
    cols = [("known: auto-accepted", "Known signs auto-accepted\n(higher = fewer questions)"),
            ("unknown (test): auto-accepted as a wrong word", "Unknown signs auto-accepted\nas a wrong word (lower = safer)"),
            ("error among auto-accepted, 20% unknown", "Error among auto-accepted words,\n20 % unknown signs (lower = safer)")]
    n = len(pt)
    fig, ax = plt.subplots(1, 3, figsize=(16, 0.5 * n + 2.2), sharey=True)
    yy = np.arange(n)[::-1]
    for a, (c, title) in zip(ax, cols):
        a.barh(yy, np.nan_to_num(pt[c].values.astype(float)), 0.55, color=[RP.color(r) for r in pt.run])
        for yv, val in zip(yy, pt[c]):
            a.text(0 if np.isnan(val) else val, yv, " n/a (nothing auto-accepted)" if np.isnan(val) else f" {val:.1%}",
                   va="center", fontsize=8.5, color=RP.INK)
        a.set_title(title, fontsize=10); a.grid(axis="y", visible=False)
        top = float(np.nanmax(pt[c].values)) if pt[c].notna().any() else 0.0
        a.set_xlim(0, max(top * 1.25, 0.05))
        a.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax[2].axvline(TARGET_RISK, color=RP.INK2, linestyle=(0, (6, 4)), linewidth=1.5)
    ax[2].text(TARGET_RISK, n - 0.69, f" target {TARGET_RISK:.0%}", fontsize=8, color=RP.INK2)
    ax[0].set_yticks(yy); ax[0].set_yticklabels(pt.configuration, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=RP.color(r)) for r in dict.fromkeys(pt.run)]
    fig.legend(handles, list(dict.fromkeys(pt.run)), loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.6, -0.04), frameon=False)
    fig.suptitle("Routing policies, cross-fitted over the 5 folds (unknown signs: test group, never used for tuning)", y=1.0)
    fig.tight_layout(); RP.save(fig, name)


# ================================================================== camera augmentation effect
def camera_aug_table(R_new, R_old):
    """Same model, same folds, without (round 1, R_old) vs with camera-angle augmentation (R_new):
    clean accuracy with McNemar's exact test, and accuracy under simulated camera angles."""
    from scipy import stats
    rn, ro = RP.robustness_table(R_new), RP.robustness_table(R_old)
    rows = []
    for m in [m for m in R_new["models"] if m in R_old["models"]]:
        both = R_new["done"] & R_old["done"]
        y = R_new["y"][both]
        cn, co = R_new["P"][m][both].argmax(1) == y, R_old["P"][m][both].argmax(1) == y
        n01, n10 = int((cn & ~co).sum()), int((~cn & co).sum())
        row = {"model": m, "clips": int(both.sum()), "top-1 without camera aug.": co.mean(),
               "top-1 with camera aug.": cn.mean(), "only right with": n01, "only right without": n10,
               "McNemar exact p": stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0}
        for g, lab, short in (("Camera yaw (° turn left/right)", "15°", "yaw 15°"), ("Camera yaw (° turn left/right)", "30°", "yaw 30°"),
                              ("Camera yaw (° turn left/right)", "45°", "yaw 45°"), ("Camera pitch (° up/down)", "20°", "pitch 20°")):
            for t, tag in ((ro, "without"), (rn, "with")):
                d = t[(t.model == m) & (t.group == g) & (t.label == lab)]
                row[f"{short} {tag}"] = float(d.accuracy.iloc[0]) if len(d) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def fig_camera_aug_effect(rob_new, rob_old, name="N0_camera_augmentation_effect"):
    """Camera-yaw / pitch accuracy of the same models without (round 1) and with camera-angle
    augmentation (this run). rob_*: report.robustness_table outputs."""
    groups = [("Camera yaw (° turn left/right)", "Camera yaw"), ("Camera pitch (° up/down)", "Camera pitch")]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    rows = []
    for a, (g, title) in zip(ax, groups):
        for t, style, tag in ((rob_old, (0, (4, 3)), "without camera aug."), (rob_new, "-", "with camera aug.")):
            for m in t.model.unique():
                clean = t[(t.model == m) & (t.group == "clean")].accuracy.iloc[0]
                d = t[(t.model == m) & (t.group == g)]
                x, acc = [0] + d.level.tolist(), [clean] + d.accuracy.tolist()
                a.plot(x, acc, color=RP.color(m), linestyle=style, marker="o", markersize=6,
                       markeredgecolor=RP.SURFACE, markeredgewidth=1.5, label=f"{m}, {tag}")
                rows += [{"model": m, "training": tag, "axis": title, "degrees": xx, "accuracy": yv}
                         for xx, yv in zip(x, acc)]
        a.set_title(title); a.set_xlabel("degrees"); a.set_ylim(0, 1)
    ax[0].set_ylabel("top-1 accuracy (held-out folds)")
    ax[1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Effect of camera-angle augmentation (same folds; dashed = round 1 without it)", y=1.02)
    fig.tight_layout(); RP.save(fig, name)
    return pd.DataFrame(rows)


# ================================================================== 4. app export (policy v2)
@torch.no_grad()
def _final_outputs(model_path, samples, kind):
    """Final-model logits + embeddings of all known clips with the LIVE app's input (prepare_clip)."""
    m, ck = E.load_model(model_path)
    fn = None if kind == "BiGRU" else graph_features
    X = torch.from_numpy(np.stack([prepare_clip(s[1], s[2], s[3], fn) for s in samples]))
    out = E.predict(m, X, "cpu", kind, want_embed=True)
    return out, ck


def build_app_policy(views, main_run, final_main, out_dir, data_dir, method, veto_run=None, final_veto=None,
                     chips_method="clustered", alpha=0.02, known_pass=KNOWN_PASS, target_risk=TARGET_RISK,
                     delta=DELTA, max_chips=MAX_CHIPS, policy_table=None, conformal=None):
    """Writes out_dir/{model.pt, stgcn_veto.pt, policy.json (v2), policy_data.npz, policy_report.json}:
    copy out_dir into the app (gesture-recognition-module-ssl400/runs/<name>/) and start
    live_app.py --model runs/<name>/model.pt. Thresholds come from ALL folds' held-out predictions
    (as calibrate_policy.py does for v1); sign centres from the final model."""
    v = views[main_run]
    veto = views.get(veto_run) if veto_run else None
    samples, _, classes = E.load_clips(data_dir)
    if classes != v.classes:
        raise SystemExit("class lists differ")
    ci = {c: i for i, c in enumerate(classes)}
    y = np.array([ci[s[0]] for s in samples])
    T = v.T_all
    L_all, y_all = v.cat("L"), v.cat("y")
    P_all = softmax(L_all / T)
    s_all = np.concatenate([v.scores(k, method, T)[0] for k in v.ks])
    tu = float(np.quantile(s_all, 1 - known_pass))
    agree = (np.concatenate([v.agree(veto, k)[0] for k in v.ks]) if veto is not None
             else np.ones(len(y_all), bool))
    keep = (s_all >= tu) & agree
    ta = accept_threshold(P_all.max(1)[keep], (P_all.argmax(1) == y_all)[keep], target_risk, delta)
    cp = fit_conformal(P_all, y_all, alpha, v.C, chips_method)

    os.makedirs(out_dir, exist_ok=True)
    shutil.copy2(final_main, os.path.join(out_dir, "model.pt"))
    fo, ck = _final_outputs(final_main, samples, "BiGRU")
    data = {"classes": np.array(classes), "centres": class_centres(fo["emb"], y, v.C).astype(np.float32)}
    if method == "knn":
        data["bank"] = fo["emb"].astype(np.float32)
    np.savez_compressed(os.path.join(out_dir, "policy_data.npz"), **data)
    policy = {
        "version": 2, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_file": "model.pt", "model_sha1": sha1(os.path.join(out_dir, "model.pt")),
        "data_file": "policy_data.npz", "temperature": T, "target_risk": target_risk, "known_pass": known_pass,
        "unknown": {"method": method, "threshold": tu},
        "accept": {"threshold": ta, "risk_upper_bound_confidence": 1 - delta,
                   "fitted_on": "known clips passing the unknown check" + (" on which both models agree" if veto else "")},
        "chips": {"method": chips_method, "alpha": alpha, "score": "LAC (1 - calibrated probability)",
                  "qhat": [float(q) for q in cp["qhat"]],
                  "cluster": None if cp["cluster"] is None else [int(c) for c in cp["cluster"]],
                  "min_chips": MIN_CHIPS, "max_chips": max_chips},
        "verify_top_k": max_chips,
        "calibrated_on": {"cv_run": main_run, "folds": v.ks, "known_clips": int(len(y_all)),
                          "augmentation": E.aug_of(v.cfg), "head": v.cfg.get("head", "linear"),
                          "outlier_exposure": bool(v.cfg.get("oe"))},
    }
    if veto is not None:
        shutil.copy2(final_veto, os.path.join(out_dir, "stgcn_veto.pt"))
        vck = torch.load(final_veto, map_location="cpu")
        policy["veto"] = {"model_file": "stgcn_veto.pt", "model_sha1": sha1(os.path.join(out_dir, "stgcn_veto.pt")),
                          "model": vck.get("model", "ST-GCN"), "streams": vck.get("streams"),
                          "rule": "auto-accept only if both models name the same sign", "cv_run": veto_run}
    json.dump(policy, open(os.path.join(out_dir, "policy.json"), "w", encoding="utf-8"), indent=1)
    rep = {"policy": {k: v_ for k, v_ in policy.items() if k != "chips"},
           "chips": {k: v_ for k, v_ in policy["chips"].items() if k not in ("qhat", "cluster")},
           "final_model_checkpoint": {k: ck.get(k) for k in ("head", "augmentation", "oe", "recipe")},
           "temperature_per_fold": v.T_cross}
    if policy_table is not None:
        rep["policy_comparison"] = policy_table.to_dict("records")
    if conformal is not None:
        rep["conformal"] = conformal.to_dict("records")
    json.dump(rep, open(os.path.join(out_dir, "policy_report.json"), "w", encoding="utf-8"), indent=1, default=float)
    print(f"policy v2 -> {out_dir}: temperature {T:.3f} | unknown if {method} < {tu:.4f} | "
          f"accept if confidence >= {ta:.3f}" + (" and the ST-GCN agrees" if veto is not None else "") +
          f" | chips: {chips_method} conformal, alpha {alpha}")
    return policy


@torch.no_grad()
def check_app_export(out_dir, data_dir, n=300):
    """Replays the app's decision path (pipeline.SignClassifier + policy.Policy) on known and unknown
    clips with the exported files, without a camera or MediaPipe."""
    from policy import Policy
    m, ck = E.load_model(os.path.join(out_dir, "model.pt"))
    pol = Policy.load(os.path.join(out_dir, "policy.json"), ck["classes"], os.path.join(out_dir, "model.pt"))
    vm = None
    if pol.veto:
        vm, _ = E.load_model(os.path.join(out_dir, pol.veto["model_file"]))
    samples, _, _ = E.load_clips(data_dir)
    unknown, umeta = E.load_unknown(data_dir)
    rng = np.random.default_rng(0)
    out = {}
    for tag, pool in (("known", samples), ("unknown (test)", [s for s, r in zip(unknown, umeta) if r["group"] == "test"])):
        routes_, sizes = [], []
        for j in rng.permutation(len(pool))[:n]:
            _, p, l, r = pool[j]
            x = torch.from_numpy(prepare_clip(p, l, r)[None])
            e = m.embed(x)
            vt = int(vm(torch.from_numpy(prepare_clip(p, l, r, graph_features)[None])).argmax()) if vm is not None else None
            d = pol.decide(m.head(e)[0].numpy(), e[0].numpy(), 5, vt)
            routes_.append(d["route"]); sizes.append(len(d["top"]))
        out[tag] = {r_: routes_.count(r_) / len(routes_) for r_ in ("accept", "verify", "unknown")}
        out[tag]["mean chips"] = float(np.mean(sizes))
    return pd.DataFrame(out).T


# ================================================================== 5. HITL simulation
HITL_CONDITIONS = {
    "A": dict(label="A · plain BiGRU, retrained on feedback", model="plain", retrain=True, outliers=False, query="policy"),
    "B": dict(label="B · BiGRU-OE, no retraining", model="oe", retrain=False, outliers=False, query="policy"),
    "C": dict(label="C · BiGRU-OE, retrained without outliers", model="oe", retrain=True, outliers=False, query="policy"),
    "D": dict(label="D · BiGRU-OE, retrained with outliers (proposed)", model="oe", retrain=True, outliers=True, query="policy"),
    "E": dict(label="E · as D, but random clips asked", model="oe", retrain=True, outliers=True, query="random"),
}
# line colours: validated adjacent order (reference palette slots 1, 3, 4, 7, 5); A = the plain BiGRU's
# blue, D = BiGRU-OE's aqua, as in every other figure
HITL_COLORS = {"A": "#257de0", "D": "#00b894", "B": "#f2a600", "C": "#6a4ce2", "E": "#ee7fac"}
HITL_MARKERS = {"A": "o", "D": "s", "B": "^", "C": "D", "E": "v"}


def hitl_splits(y, seed, fracs=(0.5, 0.15, 0.2, 0.15)):
    """Per sign: train / calibration / stream / test (fractions of its clips)."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("train", "calib", "stream", "test")}
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0]); n = len(idx)
        a = int(round(fracs[0] * n)); b = max(1, int(round(fracs[1] * n))); d = max(1, int(round(fracs[3] * n)))
        out["train"] += list(idx[:a]); out["calib"] += list(idx[a:a + b])
        out["test"] += list(idx[a + b:a + b + d]); out["stream"] += list(idx[a + b + d:])
    return {k: np.array(sorted(v)) for k, v in out.items()}


def _hitl_policy(m, X_cal, y_cal, X_bank, y_bank, method, alpha, C, device):
    c = E.predict(m, X_cal, device, "BiGRU", True)
    b = E.predict(m, X_bank, device, "BiGRU", True)
    T = fit_temperature(c["L"].astype(np.float64), y_cal)
    cen = class_centres(b["emb"], y_bank, C)
    s = unknown_scores(c["L"], c["emb"], T, cen, b["emb"])[method]
    tu = float(np.quantile(s, 1 - KNOWN_PASS))
    p = softmax(c["L"] / T); keep = s >= tu
    ta = accept_threshold(p.max(1)[keep], (p.argmax(1) == y_cal)[keep], TARGET_RISK, DELTA)
    q = fit_conformal(p, y_cal, alpha, C, "marginal")["qhat"]
    return {"T": T, "centres": cen, "bank": b["emb"], "tu": tu, "ta": ta, "qhat": q, "method": method,
            "calib_accuracy": float((p.argmax(1) == y_cal).mean())}


def _hitl_apply(m, pol, X, device):
    o = E.predict(m, X, device, "BiGRU", True)
    p = softmax(o["L"] / pol["T"])
    s = unknown_scores(o["L"], o["emb"], pol["T"], pol["centres"], pol["bank"])[pol["method"]]
    return p, s, routes(p.max(1), s, None, pol["tu"], pol["ta"])


def _hitl_test(m, pol, X_t, y_t, X_ut, device, corr0=None):
    p, s, r = _hitl_apply(m, pol, X_t, device)
    _, su, ru = _hitl_apply(m, pol, X_ut, device)
    corr = p.argmax(1) == y_t
    ka, kw, ua = (r == 0).mean(), ((r == 0) & ~corr).mean(), (ru == 0).mean()
    out = {"known top-1": corr.mean(), "known top-5": (np.argsort(-p, 1)[:, :5] == y_t[:, None]).any(1).mean(),
           "known auto-accepted": ka, "known error among auto-accepted": kw / ka if ka > 0 else np.nan,
           "known flagged unknown": (r == 2).mean(), "unknown auto-accepted": ua, "unknown flagged": (ru == 2).mean(),
           "unknown AUROC": roc_auc_score(np.r_[np.ones(len(s)), np.zeros(len(su))], np.r_[s, su]),
           "accept threshold": pol["ta"], "temperature": pol["T"]}
    for share in SHARES:
        out[f"error among auto-accepted, {share:.0%} unknown"] = open_set_error(ka, kw, ua, share)
    if corr0 is not None:
        out["negative flips (right -> wrong)"] = (corr0 & ~corr).mean()
        out["positive flips (wrong -> right)"] = (~corr0 & corr).mean()
    return out, corr


def run_hitl(data_dir, out_root, base_cfg, seed=0, rounds=4, unknown_share=0.2, init_epochs=None,
             ft_epochs=15, ft_lr=5e-4, alpha=0.02, method_plain="centre", method_oe="centre",
             promote_tol=0.01, conditions="ABCDE", log=print):
    """Simulated deployment. Known clips are split per sign into train 50 % / calibration 15 % /
    stream 20 % / test 15 %; the stream also gets unknown-sign clips ('stream' group, unknown_share
    of the stream) and is cut into `rounds` batches. Each round, for each condition:
      1. the current model + policy route the batch's signs (accept / verify / unknown);
      2. an oracle user answers what is asked: a known sign is confirmed with one tap if it is
         among the chips (conformal set), otherwise typed; an unknown sign is marked "not a known
         sign". Auto-accepted signs are never used for training (only user-verified labels);
      3. retraining: fine-tune the current model on train + all verified clips (ft_epochs, ft_lr),
         with outlier exposure on train_outliers + user-flagged unknown clips if the condition
         keeps it; the new model is PROMOTED only if its calibration accuracy is not more than
         promote_tol below the current model's; then the policy is recalibrated;
      4. evaluation on the test split + the unknown 'test' group (never in the stream).
    Results: out_root/seed_<seed>/condition_<X>.json (finished conditions are skipped on re-run)."""
    device = E.device_of()
    root = os.path.join(out_root, f"seed_{seed}")
    os.makedirs(root, exist_ok=True)
    samples, _, classes = E.load_clips(data_dir)
    unknown, umeta = E.load_unknown(data_dir)
    C = len(classes)
    ci = {c: i for i, c in enumerate(classes)}
    y = np.array([ci[s[0]] for s in samples])
    ug = np.array([r["group"] for r in umeta])
    sp = hitl_splits(y, seed)
    rng = np.random.default_rng(seed + 1)
    n_u = int(round(unknown_share / (1 - unknown_share) * len(sp["stream"])))
    u_stream = rng.choice(np.where(ug == "stream")[0], min(n_u, (ug == "stream").sum()), replace=False)
    u_test = np.where(ug == "test")[0]
    u_train = np.where(ug == "train_outliers")[0]
    items = [("k", int(j)) for j in sp["stream"]] + [("u", int(j)) for j in u_stream]
    items = [items[i] for i in rng.permutation(len(items))]
    batches = np.array_split(np.arange(len(items)), rounds)
    json.dump({"seed": seed, "sizes": {k: int(len(v)) for k, v in sp.items()}, "stream_unknown": int(len(u_stream)),
               "test_unknown": int(len(u_test)), "train_outliers": int(len(u_train)), "rounds": rounds,
               "ft_epochs": ft_epochs, "ft_lr": ft_lr, "alpha": alpha, "methods": [method_plain, method_oe]},
              open(os.path.join(root, "setup.json"), "w"), indent=1)
    log(f"HITL seed {seed}: train {len(sp['train'])}, calibration {len(sp['calib'])}, stream {len(sp['stream'])} known + "
        f"{len(u_stream)} unknown in {rounds} rounds, test {len(sp['test'])} known + {len(u_test)} unknown")

    X_all, X_u = E.inputs(samples, "BiGRU"), E.inputs(unknown, "BiGRU")
    X_cal, y_cal, X_t, y_t, X_ut = X_all[sp["calib"]], y[sp["calib"]], X_all[sp["test"]], y[sp["test"]], X_u[u_test]
    oe_pool0 = [unknown[j] for j in u_train]
    cfg = {**base_cfg, "epochs": init_epochs or base_cfg["epochs"]}

    def initial(kind):
        path = os.path.join(root, f"init_{kind}.pt")
        if os.path.exists(path):
            m, _ = E.load_model(path); return m
        head = "cosine" if kind == "oe" else "linear"
        log(f"HITL: initial {kind} model ({cfg['epochs']} epochs on the train split)")
        m, _, _ = E.fit("BiGRU", samples, sp["train"], y, C, {**cfg, "head": head, "oe": kind == "oe"},
                        seed * 100 + 11, oe_pool0 if kind == "oe" else None, log=log, tag=f"init {kind}")
        torch.save({"state_dict": m.cpu().state_dict(), "classes": classes, "model": "BiGRU", "head": head}, path)
        return m.eval()

    all_rows = []
    for cond in conditions:
        spec = HITL_CONDITIONS[cond]
        res_path = os.path.join(root, f"condition_{cond}.json")
        if os.path.exists(res_path):
            all_rows += json.load(open(res_path)); log(f"condition {cond}: already done"); continue
        t0 = time.time()
        model = copy.deepcopy(initial(spec["model"])).to(device)
        method = method_oe if spec["model"] == "oe" else method_plain
        head = "cosine" if spec["model"] == "oe" else "linear"
        fb_known, fb_unknown = [], []
        bank_idx = list(sp["train"])
        pol = _hitl_policy(model, X_cal, y_cal, X_all[bank_idx], y[bank_idx], method, alpha, C, device)
        met, corr0 = _hitl_test(model, pol, X_t, y_t, X_ut, device)
        rows = [{"condition": cond, "label": spec["label"], "round": 0, "promoted": None,
                 "train clips": len(bank_idx), "outlier clips": len(oe_pool0) if spec["model"] == "oe" else 0,
                 **met, "negative flips (right -> wrong)": 0.0, "positive flips (wrong -> right)": 0.0,
                 "user questions": 0, "cumulative user questions": 0}]
        cum_q = 0
        for r_i, b in enumerate(batches, 1):
            kj = np.array([items[i][1] for i in b if items[i][0] == "k"], int)
            uj = np.array([items[i][1] for i in b if items[i][0] == "u"], int)
            pk, _, rk = _hitl_apply(model, pol, X_all[kj], device)
            _, _, ru = _hitl_apply(model, pol, X_u[uj], device)
            if spec["query"] == "random":            # same number of questions, random clips
                n_q = int((rk != 0).sum() + (ru != 0).sum())
                pick = np.random.default_rng((seed, r_i, 77)).permutation(len(kj) + len(uj))[:n_q]
                ask_k = np.isin(np.arange(len(kj)), pick); ask_u = np.isin(np.arange(len(uj)), pick - len(kj))
            else:
                ask_k, ask_u = rk != 0, ru != 0
            S = conformal_sets(pk, pol["qhat"])
            typed = sum(int(y[kj[i]] not in chips(pk[i], S[i], MIN_CHIPS, MAX_CHIPS)) for i in np.where(ask_k)[0])
            n_q = int(ask_k.sum() + ask_u.sum()); cum_q += n_q
            stream = {"stream signs": int(len(b)), "user questions": n_q, "typed answers": int(typed),
                      "one-tap answers": n_q - int(typed), "unknown marked by the user": int(ask_u.sum()),
                      "silent errors, known": int((~ask_k & (pk.argmax(1) != y[kj])).sum()),
                      "silent errors, unknown": int((~ask_u).sum()), "cumulative user questions": cum_q}
            fb_known += list(kj[ask_k]); fb_unknown += list(uj[ask_u])
            promoted = None
            if spec["retrain"]:
                cand = copy.deepcopy(model).cpu()
                outl = (oe_pool0 + [unknown[j] for j in fb_unknown]) if spec["outliers"] else None
                tr_idx = np.r_[sp["train"], np.array(fb_known, int)]
                cand, _, _ = E.fit("BiGRU", samples, tr_idx, y, C,
                                   {**base_cfg, "head": head, "oe": bool(outl)},
                                   seed * 100 + 20 * r_i + ord(cond), outl, model=cand, epochs=ft_epochs, lr=ft_lr)
                acc_c = (E.predict(cand, X_cal, device, "BiGRU")["P"].argmax(1) == y_cal).mean()
                acc_m = (E.predict(model, X_cal, device, "BiGRU")["P"].argmax(1) == y_cal).mean()
                promoted = bool(acc_c >= acc_m - promote_tol)
                if promoted:
                    model = cand
                bank_idx = list(sp["train"]) + list(fb_known)
                pol = _hitl_policy(model, X_cal, y_cal, X_all[bank_idx], y[bank_idx], method, alpha, C, device)
            met, _ = _hitl_test(model, pol, X_t, y_t, X_ut, device, corr0)
            rows.append({"condition": cond, "label": spec["label"], "round": r_i, "promoted": promoted,
                         "train clips": len(sp["train"]) + (len(fb_known) if spec["retrain"] else 0),
                         "outlier clips": (len(oe_pool0) + len(fb_unknown)) if spec["outliers"] else
                         (len(oe_pool0) if spec["model"] == "oe" else 0), **met, **stream})
            log(f"  {cond} round {r_i}: questions {n_q} (typed {typed}), promoted {promoted}, "
                f"test acc {met['known top-1']:.3f}, unknown auto-accepted {met['unknown auto-accepted']:.3f}")
        json.dump(rows, open(res_path, "w"), indent=1, default=float)
        torch.save({"state_dict": model.cpu().state_dict(), "classes": classes, "model": "BiGRU", "head": head},
                   os.path.join(root, f"condition_{cond}_final.pt"))
        log(f"condition {cond} done in {(time.time() - t0) / 60:.1f} min")
        all_rows += rows
    return pd.DataFrame(all_rows)


def fig_hitl(df, name="N4_hitl_rounds"):
    panels = [("known top-1", "Known-sign accuracy (test split)"),
              ("known auto-accepted", "Known signs auto-accepted"),
              ("unknown auto-accepted", "Unknown signs auto-accepted (lower = safer)"),
              ("error among auto-accepted, 20% unknown", "Error among auto-accepted, 20 % unknown"),
              ("cumulative user questions", "User questions so far"),
              ("negative flips (right -> wrong)", "Forgetting: test clips right at round 0, now wrong")]
    conds = [c for c in ("A", "D", "B", "C", "E") if c in set(df.condition)]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    from matplotlib.ticker import PercentFormatter
    for a, (col, title) in zip(ax.flat, panels):
        ends = {}
        for c in conds:
            d = df[df.condition == c].sort_values("round")
            if col not in d or d[col].isna().all():
                continue
            a.plot(d["round"], d[col], color=HITL_COLORS[c], marker=HITL_MARKERS[c], markersize=7,
                   markeredgecolor=RP.SURFACE, markeredgewidth=1.5, label=d.label.iloc[0])
            ends[c] = (d["round"].iloc[-1], d[col].iloc[-1])
        lo, hi = a.get_ylim()
        for c, (x, yv) in ends.items():        # end label only where it does not collide; else the legend
            if all(abs(yv - y2) > 0.04 * (hi - lo) for c2, (_, y2) in ends.items() if c2 != c):
                a.annotate(c, (x, yv), xytext=(6, 0), textcoords="offset points", va="center",
                           fontsize=9, color=RP.INK)
        a.set_title(title, fontsize=10); a.set_xlabel("round")
        a.set_xticks(sorted(df["round"].unique()))
        if col != "cumulative user questions":
            a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=None))
    h, l = ax.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06), frameon=False, fontsize=9)
    fig.suptitle("Human-in-the-loop simulation (round 0 = before any feedback)", y=1.09)
    fig.tight_layout(); RP.save(fig, name)


# ================================================================== summary
def key_numbers(metrics_wide=None, um=None, ct=None, pt=None, hitl=None, main="BiGRU-OE", alpha=0.02):
    """One table with the numbers the thesis quotes (section, quantity, value)."""
    rows = []

    def add(sec, q, v):
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            rows.append({"section": sec, "quantity": q, "value": v})
    if metrics_wide is not None:
        for m in metrics_wide.columns:
            for k in ("Top-1 accuracy", "Top-5 accuracy", "Macro F1", "ECE (15 bins)", "AURC"):
                if k in metrics_wide.index:
                    add("recognition (5-fold CV)", f"{m}: {k}", float(metrics_wide.loc[k, m]))
    if um is not None:
        for _, r in um[um["chosen (on stream signs)"] == True].iterrows():          # noqa: E712
            add("unknown signs", f"{r.run}: chosen score", r.method)
            add("unknown signs", f"{r.run}: AUROC known vs unknown (test signs)", r["AUROC known vs unknown (test)"])
            add("unknown signs", f"{r.run}: unknown test signs passing the check", r["unknown passing the check at 95% known (test)"])
    if ct is not None:
        d = ct[ct.run == main]
        for _, r in d[(d.alpha == alpha) | d.alpha.isna()].iterrows():
            add("candidate sets", f"{main} {r.method}: coverage", r.coverage)
            add("candidate sets", f"{main} {r.method}: mean set size", r["mean set size"])
            add("candidate sets", f"{main} {r.method}: worst-sign coverage", r["worst-sign coverage"])
    if pt is not None:
        for _, r in pt.iterrows():
            for k in ("known: auto-accepted", "known: error among auto-accepted",
                      "unknown (test): auto-accepted as a wrong word", "error among auto-accepted, 20% unknown",
                      "known asked: true sign among chips", "known asked: chips shown (mean)"):
                add("routing policy", f"{r.configuration}: {k}", r[k])
    if hitl is not None and len(hitl):
        last = hitl[hitl["round"] == hitl["round"].max()]
        first = hitl[hitl["round"] == 0]
        for c in sorted(last.condition.unique()):
            a, b = first[first.condition == c], last[last.condition == c]
            for k in ("known top-1", "unknown auto-accepted", "error among auto-accepted, 20% unknown"):
                add("HITL", f"{c}: {k}, round 0 -> last", f"{a[k].mean():.3f} -> {b[k].mean():.3f}")
            add("HITL", f"{c}: user questions in total", float(b["cumulative user questions"].mean()))
    return pd.DataFrame(rows)
