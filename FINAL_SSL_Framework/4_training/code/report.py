"""Metrics, statistical tests and thesis figures for the BiGRU vs ST-GCN evaluation,
plus figures for the earlier pose-only ST-GCN study (previous_stgcn_results/).

Every fig_* function saves a 300-dpi PNG (and a PDF for LaTeX) into FIG_DIR and returns the
numbers it plotted, so every graph can be quoted exactly in the text.
"""
from __future__ import annotations

import collections
import glob
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

# ------------------------------------------------------------------ style
# Categorical slots 1-4 of the validated reference palette, fixed per model (BiGRU, ST-GCN, BiGRU-OE are
# colour-blind safe as a set of 3; the previous study only appears in its own figures).
COLORS = {"BiGRU": "#257de0", "ST-GCN": "#f47230", "BiGRU-OE": "#00b894",
          "ST-GCN pose-only (previous study)": "#f2a600"}
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SEQ_CMAP = "Blues"                     # single-hue sequential (magnitude)
DIV_CMAP = "RdBu"                      # diverging, neutral midpoint (differences)
FIG_DIR = "figures"


def setup_style(fig_dir="figures"):
    global FIG_DIR
    FIG_DIR = fig_dir
    os.makedirs(FIG_DIR, exist_ok=True)
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2, "legend.frameon": False, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + ".png"))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.show()


def color(m):
    return COLORS.get(m, "#6a4ce2")


# ------------------------------------------------------------------ loading
def load_results(results_root, models=("BiGRU", "ST-GCN")):
    """Load the out-of-fold results of each model trained by experiment.run_cv
    (results_root/<model>/fold_k/). Only folds finished by ALL requested models are used, so the
    comparison is always on the same clips. Models with no results yet are skipped."""
    fold_sets, cfgs = {}, {}
    for m in models:
        d = os.path.join(results_root, m)
        if not os.path.exists(os.path.join(d, "config.json")):
            print(f"{m}: no results in {d} - skipped"); continue
        cfgs[m] = json.load(open(os.path.join(d, "config.json")))
        fold_sets[m] = {int(f.rsplit("_", 1)[1]) for f in glob.glob(os.path.join(d, "fold_*"))
                        if os.path.exists(os.path.join(f, "DONE"))}
    models = [m for m in models if m in cfgs and fold_sets[m]]
    if not models:
        raise SystemExit("no finished folds yet")
    ks = sorted(set.intersection(*(fold_sets[m] for m in models)))
    if not ks:
        raise SystemExit(f"the models have no finished fold in common: {fold_sets}")
    ref = cfgs[models[0]]
    fold_of = np.load(os.path.join(results_root, models[0], "fold_of_clip.npy"))
    for m in models[1:]:
        assert cfgs[m]["classes"] == ref["classes"], "different class lists"
        assert (np.load(os.path.join(results_root, m, "fold_of_clip.npy")) == fold_of).all(),             f"{m} used different folds than {models[0]} (seed/folds differ) - not comparable"
    classes, N = ref["classes"], ref["n_clips"]
    R = {"cfg": cfgs, "classes": classes, "models": models, "n_folds_done": len(ks), "folds": ks,
         "fold_of_clip": fold_of, "P": {}, "emb": {}, "P_mc": {}, "mi": {},
         "hist": {m: [] for m in models}, "timing": {m: [] for m in models}, "robust": []}
    y = np.full(N, -1)
    for m in models:
        P, E = np.full((N, len(classes)), np.nan, np.float32), None
        Pmc, MI, has_mc = np.full_like(P, np.nan), np.full(N, np.nan, np.float32), True
        for k in ks:
            f = os.path.join(results_root, m, f"fold_{k}")
            d = np.load(os.path.join(f, "oof.npz"))
            P[d["idx"]] = d["P"]; y[d["idx"]] = d["y"]
            if E is None:
                E = np.full((N, d["emb"].shape[1]), np.nan, np.float32)
            E[d["idx"]] = d["emb"]
            if "P_mc" in d:
                Pmc[d["idx"]] = d["P_mc"]; MI[d["idx"]] = d["mi"]
            else:
                has_mc = False
            R["hist"][m].append(pd.DataFrame(json.load(open(os.path.join(f, "history.json")))))
            R["timing"][m].append(json.load(open(os.path.join(f, "timing.json"))))
            rp = os.path.join(f, "robustness.json")
            if os.path.exists(rp):
                R["robust"] += [{**r, "fold": k} for r in json.load(open(rp))]
        R["P"][m], R["emb"][m] = P, E
        if has_mc:
            R["P_mc"][m], R["mi"][m] = Pmc, MI
    done = y >= 0
    R["done"], R["y"] = done, y
    print(f"models: {models} | folds used: {ks}" +
          (f" | NOTE: {done.sum()} of {N} clips evaluated so far" if not done.all() else ""))
    return R


def oof(R, m):
    d = R["done"]
    return R["y"][d], R["P"][m][d]


# ------------------------------------------------------------------ metrics
def ece_bins(conf, correct, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for i in range(n_bins):
        s = b == i
        rows.append((edges[i], edges[i + 1], s.sum(), conf[s].mean() if s.any() else np.nan,
                     correct[s].mean() if s.any() else np.nan))
    df = pd.DataFrame(rows, columns=["lo", "hi", "n", "confidence", "accuracy"])
    ece = np.nansum(df.n / len(conf) * (df.accuracy - df.confidence).abs())
    return float(ece), df


def risk_coverage(conf, correct):
    o = np.argsort(-conf, kind="stable")
    err = np.cumsum(~correct[o])
    k = np.arange(1, len(conf) + 1)
    risk = err / k
    return k / len(conf), risk, float(risk.mean())


def summary_metrics(y, P):
    pred = P.argmax(1)
    rank = np.argsort(-P, 1)
    conf = P.max(1)
    correct = pred == y
    onehot = np.eye(P.shape[1])[y]
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {
        "Top-1 accuracy": correct.mean(),
        "Top-3 accuracy": (rank[:, :3] == y[:, None]).any(1).mean(),
        "Top-5 accuracy": (rank[:, :5] == y[:, None]).any(1).mean(),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
        "Macro precision": p, "Macro recall": r, "Macro F1": f,
        "Weighted F1": f1_score(y, pred, average="weighted", zero_division=0),
        "Cohen's kappa": cohen_kappa_score(y, pred),
        "MCC": matthews_corrcoef(y, pred),
        "Log loss (NLL)": float(-np.log(P[np.arange(len(y)), y] + 1e-12).mean()),
        "Brier score": float(((P - onehot) ** 2).sum(1).mean()),
        "ECE (15 bins)": ece_bins(conf, correct)[0],
        "AURC": risk_coverage(conf, correct)[2],
        "Error-detection AUROC": roc_auc_score(~correct, -conf) if (~correct).any() else np.nan,
    }


LOWER_IS_BETTER = {"Log loss (NLL)", "Brier score", "ECE (15 bins)", "AURC"}


def bootstrap(y, P, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    pred = P.argmax(1); rank5 = np.argsort(-P, 1)[:, :5]
    c1 = pred == y; c5 = (rank5 == y[:, None]).any(1)
    out = collections.defaultdict(list)
    for _ in range(B):
        s = rng.integers(0, len(y), len(y))
        out["Top-1 accuracy"].append(c1[s].mean())
        out["Top-5 accuracy"].append(c5[s].mean())
        out["Macro F1"].append(f1_score(y[s], pred[s], average="macro", zero_division=0))
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in out.items()}


def metrics_table(R, B=1000):
    rows = []
    for m in R["models"]:
        y, P = oof(R, m)
        s = summary_metrics(y, P)
        ci = bootstrap(y, P, B)
        fold_acc = [(P[R["fold_of_clip"][R["done"]] == k].argmax(1) ==
                     y[R["fold_of_clip"][R["done"]] == k]).mean()
                    for k in sorted(set(R["fold_of_clip"][R["done"]]))]
        for name, v in s.items():
            lo, hi = ci.get(name, (np.nan, np.nan))
            rows.append({"model": m, "metric": name, "value": v, "ci_low": lo, "ci_high": hi})
        rows.append({"model": m, "metric": "Top-1 accuracy, fold mean", "value": np.mean(fold_acc),
                     "ci_low": np.nan, "ci_high": np.nan, "fold_std": np.std(fold_acc, ddof=1)
                     if len(fold_acc) > 1 else np.nan})
    df = pd.DataFrame(rows)
    wide = df.pivot(index="metric", columns="model", values="value").reindex(
        list(summary_metrics(*oof(R, R["models"][0])).keys()) + ["Top-1 accuracy, fold mean"])
    return df, wide


def paired_tests(R):
    """McNemar (exact) on out-of-fold predictions, paired t-test on fold accuracies,
    Wilcoxon signed-rank on per-sign accuracies."""
    a, b = R["models"][:2]
    y, Pa = oof(R, a); _, Pb = oof(R, b)
    ca, cb = Pa.argmax(1) == y, Pb.argmax(1) == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p_mc = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    fold = R["fold_of_clip"][R["done"]]
    fa = [ca[fold == k].mean() for k in sorted(set(fold))]
    fb = [cb[fold == k].mean() for k in sorted(set(fold))]
    t = stats.ttest_rel(fa, fb) if len(fa) > 1 else None
    pa = per_sign(R)[f"{a} accuracy"]; pb = per_sign(R)[f"{b} accuracy"]
    w = stats.wilcoxon(pa, pb) if (pa != pb).any() else None
    return {
        "both correct": int((ca & cb).sum()), f"only {a} correct": n01,
        f"only {b} correct": n10, "both wrong": int((~ca & ~cb).sum()),
        "McNemar exact p": p_mc,
        "fold accuracies " + a: fa, "fold accuracies " + b: fb,
        "paired t-test p (folds)": None if t is None else float(t.pvalue),
        "Wilcoxon p (per-sign accuracy)": None if w is None else float(w.pvalue),
        "signs better with " + a: int((pa > pb).sum()), "signs better with " + b: int((pb > pa).sum()),
        "signs tied": int((pa == pb).sum()),
    }


def per_sign(R, meta=None):
    classes = R["classes"]
    rows = {"sign": classes}
    for m in R["models"]:
        y, P = oof(R, m)
        pred = P.argmax(1)
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(classes)), zero_division=0)
        rows[f"{m} accuracy"] = r; rows[f"{m} precision"] = p; rows[f"{m} F1"] = f
        rows["clips"] = s
        cm = confusion_matrix(y, pred, labels=range(len(classes)))
        np.fill_diagonal(cm, 0)
        rows[f"{m} most confused with"] = [
            "; ".join(f"{classes[j]} ({cm[i, j]})" for j in np.argsort(-cm[i])[:3] if cm[i, j] > 0)
            for i in range(len(classes))]
    df = pd.DataFrame(rows)
    if meta is not None:
        cat = {}
        for r in meta:
            cat.setdefault(r["label"], r["category"])
        df.insert(1, "category", [cat[c] for c in classes])
    return df


# ------------------------------------------------------------------ figures: dataset
def fig_dataset(meta, manifest_csv):
    labels = [r["label"] for r in meta]
    cnt = pd.Series(labels).value_counts().sort_values(ascending=False)
    cats = pd.Series([r["category"] for r in meta]).value_counts()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [3, 1.3, 1.3]})
    ax[0].bar(range(len(cnt)), cnt.values, color=COLORS["BiGRU"], width=0.8)
    ax[0].set_xticks(range(len(cnt))); ax[0].set_xticklabels(cnt.index, rotation=90, fontsize=5.5)
    ax[0].set_ylabel("clips"); ax[0].set_title(f"Clips per sign ({len(cnt)} signs, {len(labels)} clips)")
    ax[0].grid(axis="x", visible=False)
    ax[1].barh(cats.index[::-1], cats.values[::-1], color=COLORS["BiGRU"], height=0.7)
    ax[1].set_xlabel("clips"); ax[1].set_title("Clips per category"); ax[1].grid(axis="y", visible=False)
    man = pd.read_csv(manifest_csv)
    used = {r["npz"][:-4] for r in meta}
    man = man[man.video.str.rsplit(".", n=1).str[0].isin(used)]
    ax[2].hist(man.hand_coverage, bins=20, color=COLORS["BiGRU"], edgecolor=SURFACE, linewidth=1)
    ax[2].set_xlabel("fraction of frames with a hand detected"); ax[2].set_ylabel("clips")
    ax[2].set_title("Hand-landmark coverage")
    fig.tight_layout(); save(fig, "01_dataset_overview")
    return {"clips_per_sign_min": int(cnt.min()), "median": float(cnt.median()), "max": int(cnt.max()),
            "mean_hand_coverage": float(man.hand_coverage.mean())}


# ------------------------------------------------------------------ figures: training
def _band(ax, df_list, col, m, label=True):
    E = df_list[0].epoch.values
    V = np.stack([d[col].values for d in df_list])
    mu = V.mean(0)
    ax.plot(E, mu, color=color(m), label=m if label else None)
    if len(V) > 1:
        ax.fill_between(E, V.min(0), V.max(0), color=color(m), alpha=0.15, linewidth=0)
    return mu


def fig_learning_curves(R):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    spec = [("train_loss", "Training loss (label-smoothed CE)"), ("val_loss", "Held-out loss (NLL)"),
            ("lr", "Learning rate (OneCycle)"), ("train_accuracy", "Training accuracy (augmented)"),
            ("val_accuracy", "Held-out top-1 accuracy"), ("val_f1_macro", "Held-out macro-F1")]
    out = {}
    for a, (col, title) in zip(ax.flat, spec):
        for m in R["models"]:
            out[(m, col)] = _band(a, R["hist"][m], col, m)
        a.set_title(title); a.set_xlabel("epoch")
        if "accuracy" in col or "f1" in col:
            a.set_ylim(0, 1)
    ax[0, 0].legend()
    fig.suptitle(f"Learning curves: mean over {R['n_folds_done']} folds, band = min–max", y=1.0)
    fig.tight_layout(); save(fig, "02_learning_curves")
    gap = {m: float(R["hist"][m][0].train_accuracy.iloc[-1] - R["hist"][m][0].val_accuracy.iloc[-1])
           for m in R["models"]}
    return {"final_train_minus_val_acc_fold1": gap}


def fig_generalisation_gap(R):
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in R["models"]:
        gaps = [d.train_accuracy.values - d.val_accuracy.values for d in R["hist"][m]]
        G = np.stack(gaps); E = R["hist"][m][0].epoch.values
        ax.plot(E, G.mean(0), color=color(m), label=m)
        ax.fill_between(E, G.min(0), G.max(0), color=color(m), alpha=0.15, linewidth=0)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xlabel("epoch"); ax.set_ylabel("train acc − held-out acc")
    ax.set_title("Generalisation gap (negative = augmentation makes training harder than test)")
    ax.legend(); fig.tight_layout(); save(fig, "03_generalisation_gap")


def fig_fold_accuracy(R):
    fold = R["fold_of_clip"][R["done"]]
    ks = sorted(set(fold))
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(R["models"])
    res = {}
    for i, m in enumerate(R["models"]):
        y, P = oof(R, m)
        acc = [(P[fold == k].argmax(1) == y[fold == k]).mean() for k in ks]
        res[m] = acc
        x = np.arange(len(ks)) + (i - (len(R["models"]) - 1) / 2) * w
        bars = ax.bar(x, acc, w * 0.92, color=color(m), label=f"{m} (mean {np.mean(acc):.3f})")
        for b, v in zip(bars, acc):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"fold {k}" for k in ks])
    lo = min(min(v) for v in res.values())
    ax.set_ylim(max(0, lo - 0.1), 1.0); ax.set_ylabel("top-1 accuracy on held-out fold")
    ax.set_title("Accuracy per cross-validation fold"); ax.legend(loc="lower right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); save(fig, "04_fold_accuracy")
    return res


# ------------------------------------------------------------------ figures: overall
def fig_metric_summary(R, df):
    keys = ["Top-1 accuracy", "Top-5 accuracy", "Balanced accuracy", "Macro precision", "Macro F1",
            "Weighted F1", "Cohen's kappa", "MCC"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.8 / len(R["models"])
    for i, m in enumerate(R["models"]):
        d = df[df.model == m].set_index("metric").loc[keys]
        x = np.arange(len(keys)) + (i - (len(R["models"]) - 1) / 2) * w
        err = np.array([d.value - d.ci_low, d.ci_high - d.value])
        err = np.where(np.isnan(err), 0, err)
        bars = ax.bar(x, d.value, w * 0.92, color=color(m), label=m, yerr=err, capsize=3,
                      error_kw={"ecolor": INK2, "elinewidth": 1})
        for b, v in zip(bars, d.value):
            ax.text(b.get_x() + b.get_width() / 2, 0.02, f"{v:.3f}", ha="center", va="bottom",
                    rotation=90, fontsize=7.5, color=SURFACE)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, rotation=20, ha="right")
    ax.set_ylim(0, 1.02); ax.set_title("Classification metrics, out-of-fold (error bars: 95% bootstrap CI)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2); ax.grid(axis="x", visible=False)
    fig.tight_layout(); save(fig, "05_metric_summary")


def fig_topk(R, kmax=10):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    out = {}
    for m in R["models"]:
        y, P = oof(R, m)
        rank = np.argsort(-P, 1)
        acc = [(rank[:, :k] == y[:, None]).any(1).mean() for k in range(1, kmax + 1)]
        out[m] = acc
        ax.plot(range(1, kmax + 1), acc, marker="o", markersize=5, color=color(m), label=m)
    ax.set_xlabel("k"); ax.set_ylabel("top-k accuracy"); ax.set_xticks(range(1, kmax + 1))
    ax.set_title("Top-k accuracy"); ax.legend(loc="lower right")
    fig.tight_layout(); save(fig, "06_topk_accuracy")
    return out


def _class_order(R, meta):
    cat = {}
    for r in meta:
        cat.setdefault(r["label"], r["category"])
    order = sorted(range(len(R["classes"])), key=lambda i: (cat[R["classes"][i]], R["classes"][i]))
    return order, cat


def fig_confusion(R, meta):
    order, cat = _class_order(R, meta)
    names = [R["classes"][i] for i in order]
    for m in R["models"]:
        y, P = oof(R, m)
        cm = confusion_matrix(y, P.argmax(1), labels=order, normalize="true")
        fig, ax = plt.subplots(figsize=(13, 12))
        im = ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=1)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=5.5)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=5.5)
        ax.grid(False)
        cats = [cat[n] for n in names]
        for i in range(1, len(cats)):
            if cats[i] != cats[i - 1]:
                ax.axhline(i - 0.5, color=INK2, linewidth=0.5); ax.axvline(i - 0.5, color=INK2, linewidth=0.5)
        ax.set_xlabel("predicted sign"); ax.set_ylabel("true sign")
        ax.set_title(f"{m}: row-normalised confusion matrix (signs grouped by category)")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="fraction of the true sign's clips")
        fig.tight_layout(); save(fig, f"07_confusion_matrix_{m.replace('-', '').lower()}")


def fig_confusion_difference(R, meta):
    a, b = R["models"][:2]
    order, _ = _class_order(R, meta)
    names = [R["classes"][i] for i in order]
    y, Pa = oof(R, a); _, Pb = oof(R, b)
    D = (confusion_matrix(y, Pa.argmax(1), labels=order, normalize="true")
         - confusion_matrix(y, Pb.argmax(1), labels=order, normalize="true"))
    fig, ax = plt.subplots(figsize=(13, 12))
    v = np.abs(D).max() or 1
    im = ax.imshow(D, cmap=DIV_CMAP, vmin=-v, vmax=v)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=5.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=5.5); ax.grid(False)
    ax.set_title(f"Confusion difference ({a} − {b}). Diagonal blue = {a} better; off-diagonal red = {a} confuses less")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    fig.tight_layout(); save(fig, "08_confusion_difference")


def fig_top_confusions(R, n=15):
    fig, ax = plt.subplots(1, len(R["models"]), figsize=(7 * len(R["models"]), 5.5))
    ax = np.atleast_1d(ax); out = {}
    for a, m in zip(ax, R["models"]):
        y, P = oof(R, m)
        cm = confusion_matrix(y, P.argmax(1), labels=range(len(R["classes"])))
        np.fill_diagonal(cm, 0)
        flat = np.argsort(-cm, axis=None)[:n]
        pairs = [(R["classes"][i // cm.shape[1]], R["classes"][i % cm.shape[1]], cm.flat[i]) for i in flat]
        out[m] = pairs
        a.barh([f"{t} → {p}" for t, p, _ in pairs][::-1], [c for *_, c in pairs][::-1], color=color(m), height=0.7)
        a.set_xlabel("clips misclassified"); a.set_title(f"{m}: most frequent confusions (true → predicted)")
        a.grid(axis="y", visible=False)
    fig.tight_layout(); save(fig, "09_top_confusions")
    return out


# ------------------------------------------------------------------ figures: per sign
def fig_per_sign_scatter(R, ps, n_label=12):
    a, b = R["models"][:2]
    x, yv = ps[f"{b} accuracy"].values, ps[f"{a} accuracy"].values
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle="--")
    ax.scatter(x, yv, s=18 + ps.clips.values, color=COLORS["BiGRU"], alpha=0.7,
               edgecolor=SURFACE, linewidth=1)
    d = yv - x
    for i in np.argsort(-np.abs(d))[:n_label]:
        ax.annotate(ps.sign[i], (x[i], yv[i]), fontsize=7.5, xytext=(4, 2), textcoords="offset points", color=INK)
    ax.set_xlabel(f"{b} per-sign accuracy (recall)"); ax.set_ylabel(f"{a} per-sign accuracy (recall)")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_title(f"Per-sign accuracy: above the line = {a} better\n(marker size = clips; "
                 f"{(d > 0).sum()} signs better with {a}, {(d < 0).sum()} with {b}, {(d == 0).sum()} tied)")
    fig.tight_layout(); save(fig, "10_per_sign_scatter")


def fig_per_sign_sorted(R, ps):
    a = R["models"][0]
    s = ps.sort_values(f"{a} accuracy")
    fig, ax = plt.subplots(figsize=(17, 5))
    x = np.arange(len(s)); w = 0.8 / len(R["models"])
    for i, m in enumerate(R["models"]):
        ax.bar(x + (i - (len(R["models"]) - 1) / 2) * w, s[f"{m} accuracy"], w * 0.95, color=color(m), label=m)
    ax.axhline(0.6, color=INK2, linestyle="--", linewidth=1)
    ax.text(len(s) - 0.5, 0.61, "60% pruning rule", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(s.sign, rotation=90, fontsize=6)
    ax.set_ylabel("accuracy (recall)"); ax.set_ylim(0, 1.02); ax.grid(axis="x", visible=False)
    ax.set_title(f"Per-sign accuracy, sorted by {a}"); ax.legend(loc="lower right")
    fig.tight_layout(); save(fig, "11_per_sign_sorted")


def fig_per_sign_distribution(R, ps):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, metric in zip(ax, ["accuracy", "F1"]):
        data = [ps[f"{m} {metric}"].values for m in R["models"]]
        bp = a.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                       medianprops={"color": INK}, whiskerprops={"color": INK2}, capprops={"color": INK2})
        for patch, m in zip(bp["boxes"], R["models"]):
            patch.set_facecolor(color(m)); patch.set_alpha(0.35); patch.set_edgecolor(color(m))
        rng = np.random.default_rng(0)
        for i, (d, m) in enumerate(zip(data, R["models"]), 1):
            a.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=12, color=color(m), alpha=0.8, zorder=3)
        a.set_xticks(range(1, len(R["models"]) + 1)); a.set_xticklabels(R["models"])
        a.set_ylabel(f"per-sign {metric}"); a.set_title(f"Distribution of per-sign {metric} ({len(ps)} signs)")
        a.grid(axis="x", visible=False)
    fig.tight_layout(); save(fig, "12_per_sign_distribution")


def fig_per_category(R, ps, meta):
    cat_of = {}
    for r in meta:
        cat_of.setdefault(r["label"], r["category"])
    fold = None
    rows = []
    for m in R["models"]:
        y, P = oof(R, m)
        c = P.argmax(1) == y
        cats = np.array([cat_of[R["classes"][i]] for i in y])
        for k in sorted(set(cats)):
            rows.append({"model": m, "category": k, "accuracy": c[cats == k].mean(), "n": (cats == k).sum()})
    df = pd.DataFrame(rows)
    order = df[df.model == R["models"][0]].sort_values("accuracy").category.tolist()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    h = 0.8 / len(R["models"])
    for i, m in enumerate(R["models"]):
        d = df[df.model == m].set_index("category").loc[order]
        ax.barh(np.arange(len(order)) + (i - (len(R["models"]) - 1) / 2) * h, d.accuracy, h * 0.92,
                color=color(m), label=m)
    n = df[df.model == R["models"][0]].set_index("category").loc[order].n
    ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{c} (n={k})" for c, k in zip(order, n)])
    ax.set_xlim(0, 1); ax.set_xlabel("top-1 accuracy"); ax.grid(axis="y", visible=False)
    ax.set_title("Accuracy by sign category"); ax.legend(loc="lower right")
    fig.tight_layout(); save(fig, "13_per_category_accuracy")
    return df


def fig_accuracy_vs_support(R, ps):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    out = {}
    for m in R["models"]:
        ax.scatter(ps.clips, ps[f"{m} accuracy"], s=22, color=color(m), alpha=0.7, label=m,
                   edgecolor=SURFACE, linewidth=1)
        r = stats.spearmanr(ps.clips, ps[f"{m} accuracy"])
        out[m] = (float(r.statistic), float(r.pvalue))
    ax.set_xscale("log"); ax.set_xlabel("clips of the sign (log scale)"); ax.set_ylabel("per-sign accuracy")
    ax.set_title("Does accuracy depend on how many clips a sign has?\n" +
                 ", ".join(f"{m}: Spearman ρ={v[0]:.2f}" for m, v in out.items()))
    ax.legend(loc="lower right"); fig.tight_layout(); save(fig, "14_accuracy_vs_support")
    return out


# ------------------------------------------------------------------ figures: confidence
def fig_reliability(R):
    fig, ax = plt.subplots(1, len(R["models"]), figsize=(5.5 * len(R["models"]), 5), sharey=True)
    ax = np.atleast_1d(ax); out = {}
    for a, m in zip(ax, R["models"]):
        y, P = oof(R, m)
        conf, correct = P.max(1), P.argmax(1) == y
        e, df = ece_bins(conf, correct)
        out[m] = e
        mid = (df.lo + df.hi) / 2
        a.bar(mid, df.accuracy, width=df.hi - df.lo, color=color(m), alpha=0.85, edgecolor=SURFACE,
              linewidth=2, label="accuracy in bin")
        a.plot([0, 1], [0, 1], color=INK2, linestyle="--", linewidth=1, label="perfect calibration")
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xlabel("confidence (max softmax)")
        a.set_title(f"{m}: reliability, ECE = {e:.3f}")
        ax2 = a.inset_axes([0.08, 0.62, 0.35, 0.3])
        ax2.bar(mid, df.n, width=df.hi - df.lo, color=INK2); ax2.set_yticks([]); ax2.set_title("clips per bin", fontsize=7)
        ax2.tick_params(labelsize=6); ax2.grid(False)
    ax[0].set_ylabel("accuracy"); ax[-1].legend(loc="lower right")
    fig.tight_layout(); save(fig, "15_reliability_diagram")
    return out


def fig_confidence_hist(R):
    fig, ax = plt.subplots(1, len(R["models"]), figsize=(5.5 * len(R["models"]), 4), sharey=True)
    ax = np.atleast_1d(ax)
    for a, m in zip(ax, R["models"]):
        y, P = oof(R, m)
        conf, correct = P.max(1), P.argmax(1) == y
        bins = np.linspace(0, 1, 26)
        a.hist(conf[correct], bins, color=color(m), alpha=0.85, label=f"correct ({correct.sum()})")
        a.hist(conf[~correct], bins, color=INK2, alpha=0.85, label=f"wrong ({(~correct).sum()})")
        a.axvline(0.5, color=INK, linestyle=":", linewidth=1)
        a.text(0.51, a.get_ylim()[1] * 0.9, "app's 'not sure' line", fontsize=7.5, color=INK)
        a.set_yscale("log"); a.set_xlabel("confidence"); a.set_title(f"{m}: confidence of correct vs wrong")
        a.legend(loc="upper left")
    ax[0].set_ylabel("clips (log scale)")
    fig.tight_layout(); save(fig, "16_confidence_histogram")


def fig_risk_coverage(R):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    out = {}
    for m in R["models"]:
        y, P = oof(R, m)
        conf, correct = P.max(1), P.argmax(1) == y
        cov, risk, aurc = risk_coverage(conf, correct)
        ax[0].plot(cov, risk, color=color(m), label=f"{m} (AURC {aurc:.4f})")
        ths = np.linspace(0, 0.99, 100)
        ax[1].plot(ths, [(conf >= t).mean() for t in ths], color=color(m), label=f"{m} coverage")
        ax[1].plot(ths, [correct[conf >= t].mean() if (conf >= t).any() else np.nan for t in ths],
                   color=color(m), linestyle="--", label=f"{m} accuracy of accepted")
        out[m] = {"AURC": aurc,
                  "coverage at 2% risk": float(cov[risk <= 0.02].max()) if (risk <= 0.02).any() else 0.0,
                  "coverage at 5% risk": float(cov[risk <= 0.05].max()) if (risk <= 0.05).any() else 0.0,
                  "accepted at 0.5 conf": float((conf >= 0.5).mean()),
                  "accuracy of accepted at 0.5": float(correct[conf >= 0.5].mean())}
    ax[0].set_xlabel("coverage (fraction of clips answered, most confident first)")
    ax[0].set_ylabel("risk (error rate among answered)"); ax[0].set_title("Risk–coverage curve (lower is better)")
    ax[0].legend()
    ax[1].axvline(0.5, color=INK, linestyle=":", linewidth=1)
    ax[1].set_xlabel("confidence threshold"); ax[1].set_ylim(0, 1.01)
    ax[1].set_title("Threshold sweep (app uses 0.5)"); ax[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); save(fig, "17_risk_coverage")
    return out


def fig_error_detection_roc(R):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    out = {}
    for m in R["models"]:
        y, P = oof(R, m)
        conf, wrong = P.max(1), P.argmax(1) != y
        fpr, tpr, _ = roc_curve(wrong, -conf)
        auc = roc_auc_score(wrong, -conf); out[m] = auc
        ax.plot(fpr, tpr, color=color(m), label=f"{m} (AUROC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=INK2, linestyle="--", linewidth=1)
    ax.set_xlabel("false-alarm rate (correct predictions flagged)")
    ax.set_ylabel("detection rate (wrong predictions flagged)")
    ax.set_title("Detecting misclassifications by low confidence"); ax.legend(loc="lower right")
    fig.tight_layout(); save(fig, "18_error_detection_roc")
    return out


# ------------------------------------------------------------------ uncertainty methods
LINESTYLES = ["-", "--", ":", "-.", (0, (6, 1.5, 1, 1.5, 1, 1.5))]


def _softmax_T(P, T):
    z = np.log(P + 1e-12) / T            # log-softmax / T == logits / T up to a per-row constant
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(P, y):
    from scipy.optimize import minimize_scalar
    def nll(logT):
        Q = _softmax_T(P, np.exp(logT))
        return -np.log(Q[np.arange(len(y)), y] + 1e-12).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def uncertainty_scores(R, m):
    """{method: (probabilities, confidence score: higher = more certain)} on out-of-fold clips.
    Temperature is cross-fitted: clips of fold k use T fitted on the other folds' predictions,
    so no clip is scored with a temperature learned from itself."""
    y, P = oof(R, m)
    fold = R["fold_of_clip"][R["done"]]
    ks = sorted(set(fold))
    Pt, temps = np.empty_like(P), {}
    for k in ks:
        s = fold == k
        T = fit_temperature(P[~s], y[~s]) if len(ks) > 1 else fit_temperature(P, y)
        temps[int(k)] = T
        Pt[s] = _softmax_T(P[s], T)
    ent = lambda Q: -(Q * np.log(Q + 1e-12)).sum(1)
    out = {"Softmax (max prob)": (P, P.max(1)),
           "Predictive entropy": (P, -ent(P)),
           "Temperature scaling": (Pt, Pt.max(1))}
    if m in R["P_mc"]:
        Pm, mi = R["P_mc"][m][R["done"]], R["mi"][m][R["done"]]
        out["MC Dropout (entropy)"] = (Pm, -ent(Pm))
        out["MC Dropout (mutual info)"] = (Pm, -mi)
    return y, out, temps


def uncertainty_table(R):
    rows, temps = [], {}
    for m in R["models"]:
        y, meth, temps[m] = uncertainty_scores(R, m)
        for name, (Q, score) in meth.items():
            correct = Q.argmax(1) == y
            cov, risk, aurc = risk_coverage(score, correct)
            onehot = np.eye(Q.shape[1])[y]
            rows.append({"model": m, "method": name, "accuracy": correct.mean(),
                         "ECE": ece_bins(Q.max(1), correct)[0],
                         "NLL": float(-np.log(Q[np.arange(len(y)), y] + 1e-12).mean()),
                         "Brier": float(((Q - onehot) ** 2).sum(1).mean()),
                         "AURC": aurc,
                         "Error-detection AUROC": roc_auc_score(~correct, -score),
                         "Coverage at 5% risk": float(cov[risk <= 0.05].max()) if (risk <= 0.05).any() else 0.0,
                         "Coverage at 2% risk": float(cov[risk <= 0.02].max()) if (risk <= 0.02).any() else 0.0})
    return pd.DataFrame(rows), temps


def fig_uncertainty_methods(R, ut):
    cols = [("ECE", "lower better"), ("NLL", "lower better"), ("Brier", "lower better"), ("AURC", "lower better"),
            ("Error-detection AUROC", "higher better"), ("Coverage at 5% risk", "higher better")]
    methods = list(dict.fromkeys(ut.method))
    fig, ax = plt.subplots(2, 3, figsize=(16, 7.5))
    w = 0.8 / len(R["models"])
    for a, (c, note) in zip(ax.flat, cols):
        for i, m in enumerate(R["models"]):
            d = ut[ut.model == m].set_index("method").reindex(methods)
            x = np.arange(len(methods)) + (i - (len(R["models"]) - 1) / 2) * w
            bars = a.bar(x, d[c], w * 0.92, color=color(m), label=m)
            for b, v in zip(bars, d[c]):
                if np.isfinite(v):
                    a.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        a.set_xticks(range(len(methods))); a.set_xticklabels([t.replace(" (", "\n(") if "(" in t else t.replace(" ", "\n", 1)
                                                            for t in methods], fontsize=7.5)
        a.set_title(f"{c} ({note})"); a.grid(axis="x", visible=False); a.margins(y=0.2)
    ax.flat[0].legend(loc="upper right")
    fig.suptitle("Uncertainty methods, out-of-fold (temperature cross-fitted on the other folds; MC Dropout = 20 passes)", y=1.0)
    fig.tight_layout(); save(fig, "26_uncertainty_methods")


def fig_uncertainty_risk_coverage(R):
    fig, ax = plt.subplots(1, len(R["models"]), figsize=(6.5 * len(R["models"]), 4.8), sharey=True)
    ax = np.atleast_1d(ax)
    for a, m in zip(ax, R["models"]):
        y, meth, _ = uncertainty_scores(R, m)
        for (name, (Q, score)), ls in zip(meth.items(), LINESTYLES):
            cov, risk, aurc = risk_coverage(score, Q.argmax(1) == y)
            a.plot(cov, risk, color=color(m), linestyle=ls, linewidth=1.8, label=f"{name} (AURC {aurc:.4f})")
        a.axhline(0.05, color=INK2, linewidth=1)
        a.text(0.01, 0.052, "5% risk", fontsize=8, color=INK2)
        a.set_xlabel("coverage"); a.set_title(f"{m}: risk–coverage by uncertainty method"); a.legend(fontsize=7.5)
    ax[0].set_ylabel("selective risk (error rate of answered clips)")
    fig.tight_layout(); save(fig, "27_uncertainty_risk_coverage")


def fig_reliability_methods(R):
    show = ["Softmax (max prob)", "Temperature scaling", "MC Dropout (entropy)"]
    fig, ax = plt.subplots(len(R["models"]), len(show), figsize=(4.6 * len(show), 4.4 * len(R["models"])),
                           squeeze=False)
    for r, m in enumerate(R["models"]):
        y, meth, temps = uncertainty_scores(R, m)
        for c, name in enumerate(show):
            a = ax[r, c]
            if name not in meth:
                a.axis("off"); continue
            Q = meth[name][0]
            e, df = ece_bins(Q.max(1), Q.argmax(1) == y)
            mid = (df.lo + df.hi) / 2
            a.bar(mid, df.accuracy, width=df.hi - df.lo, color=color(m), edgecolor=SURFACE, linewidth=2)
            a.plot([0, 1], [0, 1], color=INK2, linestyle="--", linewidth=1)
            extra = f", mean T={np.mean(list(temps.values())):.2f}" if name == "Temperature scaling" else ""
            a.set_title(f"{m} · {name.split(' (')[0]}\nECE {e:.3f}{extra}", fontsize=10)
            a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xlabel("confidence"); a.set_ylabel("accuracy")
    fig.tight_layout(); save(fig, "28_reliability_by_method")


def fig_mc_mutual_information(R):
    ms = [m for m in R["models"] if m in R["mi"]]
    if not ms:
        print("no MC Dropout outputs"); return
    fig, ax = plt.subplots(1, len(ms), figsize=(5.5 * len(ms), 4), squeeze=False)
    for a, m in zip(ax[0], ms):
        y, _ = oof(R, m)
        Pm, mi = R["P_mc"][m][R["done"]], R["mi"][m][R["done"]]
        ok = Pm.argmax(1) == y
        bins = np.linspace(0, max(mi.max(), 1e-3), 30)
        a.hist(mi[ok], bins, color=color(m), alpha=0.85, label=f"correct ({ok.sum()})")
        a.hist(mi[~ok], bins, color=INK2, alpha=0.85, label=f"wrong ({(~ok).sum()})")
        a.set_yscale("log"); a.set_xlabel("mutual information (epistemic uncertainty)")
        a.set_title(f"{m}: MC Dropout mutual information"); a.legend()
    ax[0, 0].set_ylabel("clips (log scale)")
    fig.tight_layout(); save(fig, "29_mc_dropout_mutual_information")


# ------------------------------------------------------------------ figures: robustness
def robustness_table(R):
    df = pd.DataFrame(R["robust"])
    if df.empty:
        return df
    pooled = (df.assign(correct=df.accuracy * df.n).groupby(["model", "group", "label", "level"], sort=False)
              .agg(correct=("correct", "sum"), n=("n", "sum"), fold_std=("accuracy", "std")).reset_index())
    pooled["accuracy"] = pooled.correct / pooled.n
    return pooled.drop(columns="correct")


def fig_robustness(R):
    t = robustness_table(R)
    if t.empty:
        print("no robustness results"); return t
    groups = [g for g in t.group.unique() if g != "clean"]
    nc = 3; nr = int(np.ceil(len(groups) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(15, 4 * nr), sharey=True)
    for a, g in zip(ax.flat, groups):
        for m in R["models"]:
            clean = t[(t.model == m) & (t.group == "clean")]
            d = pd.concat([clean, t[(t.model == m) & (t.group == g)]])
            a.errorbar(range(len(d)), d.accuracy, yerr=d.fold_std.fillna(0), color=color(m), marker="o",
                       markersize=6, capsize=3, label=m)
        a.set_xticks(range(len(d))); a.set_xticklabels(["clean"] + d.label.tolist()[1:])
        a.set_title(g); a.set_ylim(0, 1)
    for a in ax.flat[len(groups):]:
        a.axis("off")
    for a in ax[:, 0]:
        a.set_ylabel("top-1 accuracy")
    ax.flat[0].legend(loc="lower left")
    fig.suptitle("Robustness on held-out folds (perturbations applied to raw landmarks; error bars = std over folds)", y=1.0)
    fig.tight_layout(); save(fig, "19_robustness")
    return t


def fig_robustness_drop(R):
    t = robustness_table(R)
    if t.empty:
        return
    clean = t[t.group == "clean"].set_index("model").accuracy
    t = t[t.group != "clean"].copy()
    t["drop"] = t.apply(lambda r: clean[r.model] - r.accuracy, axis=1)
    worst = t.loc[t.groupby(["model", "group"])["level"].transform(lambda s: s == s.iloc[-1]).values]
    a = R["models"][0]
    g = worst.pivot(index="group", columns="model", values="drop")
    fig, ax = plt.subplots(figsize=(9, 4))
    h = 0.8 / len(R["models"])
    for i, m in enumerate(R["models"]):
        ax.barh(np.arange(len(g)) + (i - (len(R["models"]) - 1) / 2) * h, g[m], h * 0.92, color=color(m), label=m)
    lab = worst[worst.model == a].set_index("group").label.loc[g.index]
    ax.set_yticks(range(len(g))); ax.set_yticklabels([f"{k} [{v}]" for k, v in zip(g.index, lab)], fontsize=8.5)
    ax.set_xlabel("accuracy drop vs clean (percentage points / 100)"); ax.grid(axis="y", visible=False)
    ax.set_title("Accuracy lost at the strongest level of each perturbation (shorter = more robust)")
    ax.legend(loc="lower right"); fig.tight_layout(); save(fig, "20_robustness_drop")


def fig_camera_angle(R, prev_dir=None):
    """Camera yaw, pitch and roll for the new models, with the previous pose-only ST-GCN's
    yaw 15/30 and tilt (roll) 10 results where available. Left: accuracy; right: fraction of
    clean accuracy kept (comparable across studies with different clean accuracy)."""
    t = robustness_table(R)
    if t.empty:
        return
    groups = [("Camera yaw (° turn left/right)", "yaw"), ("Camera pitch (° up/down)", "pitch"),
              ("In-plane rotation (°)", "roll")]
    prev = None
    if prev_dir and os.path.exists(os.path.join(prev_dir, "robustness", "robustness.csv")):
        p = pd.read_csv(os.path.join(prev_dir, "robustness", "robustness.csv")).set_index("condition").accuracy
        prev = {"yaw": [(0, p["clean"])] + [(d, p[f"yaw_{d}deg"]) for d in (15, 30) if f"yaw_{d}deg" in p],
                "roll": [(0, p["clean"])] + [(10, p["tilt_10deg"])] if "tilt_10deg" in p else None, "clean": p["clean"]}
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharey="row")
    rows = []
    for c, (g, key) in enumerate(groups):
        for m in R["models"]:
            clean = t[(t.model == m) & (t.group == "clean")].accuracy.iloc[0]
            d = t[(t.model == m) & (t.group == g)]
            x = [0] + d.level.tolist(); acc = [clean] + d.accuracy.tolist()
            ax[0, c].plot(x, acc, color=color(m), marker="o", markersize=6, label=m)
            ax[1, c].plot(x, np.array(acc) / clean, color=color(m), marker="o", markersize=6, label=m)
            rows += [{"model": m, "axis": key, "degrees": a, "accuracy": b, "relative": b / clean} for a, b in zip(x, acc)]
        if prev is not None and prev.get(key):
            x, acc = zip(*prev[key])
            ax[0, c].plot(x, acc, color=color(PREV), marker="s", markersize=6, label=PREV)
            ax[1, c].plot(x, np.array(acc) / prev["clean"], color=color(PREV), marker="s", markersize=6, label=PREV)
            rows += [{"model": PREV, "axis": key, "degrees": a, "accuracy": b, "relative": b / prev["clean"]}
                     for a, b in zip(x, acc)]
        ax[0, c].set_title(g); ax[1, c].set_xlabel("degrees")
    ax[0, 0].set_ylabel("top-1 accuracy"); ax[1, 0].set_ylabel("fraction of clean accuracy kept")
    ax[0, 0].set_ylim(0, 1); ax[1, 0].set_ylim(0, 1.05)
    ax[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Camera-angle robustness (simulated by rotating the 3D landmarks; previous study: pose-only, own test set)", y=1.0)
    fig.tight_layout(); save(fig, "30_camera_angle")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures: efficiency
def fig_efficiency(R, lat):
    rows = []
    for m in R["models"]:
        tm = R["timing"][m]
        rows.append({"model": m,
                     "Parameters (millions)": tm[0]["params"] / 1e6,
                     "Size on disk (MB)": lat[m]["size_mb"],
                     "CPU latency, 1 thread, 1 clip (ms)": lat[m]["cpu"]["mean_ms"],
                     "GPU latency, 1 clip (ms)": lat[m].get("gpu", {}).get("mean_ms", np.nan),
                     "Training compute per fold (min)": np.mean([t["train_compute_seconds"] for t in tm]) / 60})
    df = pd.DataFrame(rows).set_index("model")
    cols = [c for c in df.columns if df[c].notna().any()]
    fig, ax = plt.subplots(1, len(cols), figsize=(3.3 * len(cols), 3.6))
    for a, c in zip(ax, cols):
        bars = a.bar(df.index, df[c], color=[color(m) for m in df.index], width=0.6)
        for b, v in zip(bars, df[c]):
            a.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
        a.set_title(c, fontsize=9.5); a.grid(axis="x", visible=False); a.margins(y=0.15)
    fig.suptitle("Model cost (each panel has its own scale)", y=1.02)
    fig.tight_layout(); save(fig, "21_efficiency")
    return df


def fig_tsne(R, max_points=2484, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    fig, ax = plt.subplots(1, len(R["models"]), figsize=(6.5 * len(R["models"]), 6))
    ax = np.atleast_1d(ax); out = {}
    for a, m in zip(ax, R["models"]):
        y, P = oof(R, m)
        E = R["emb"][m][R["done"]]
        E = (E - E.mean(0)) / (E.std(0) + 1e-6)
        Z = PCA(min(50, E.shape[1]), random_state=seed).fit_transform(E)
        sil = silhouette_score(Z, y); out[m] = float(sil)
        Y2 = TSNE(2, init="pca", perplexity=30, random_state=seed).fit_transform(Z)
        ok = P.argmax(1) == y
        a.scatter(Y2[ok, 0], Y2[ok, 1], s=5, color=color(m), alpha=0.6, label="correct", linewidth=0)
        a.scatter(Y2[~ok, 0], Y2[~ok, 1], s=14, color=INK, marker="x", linewidth=0.8, label="misclassified")
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        a.set_title(f"{m}: t-SNE of held-out embeddings\n(silhouette by sign, 50-D PCA space = {sil:.3f})")
        a.legend(loc="lower right", markerscale=2)
    fig.tight_layout(); save(fig, "22_tsne_embeddings")
    return out


def fig_paired(R, tests):
    a, b = R["models"][:2]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
    M = np.array([[tests["both correct"], tests[f"only {a} correct"]],
                  [tests[f"only {b} correct"], tests["both wrong"]]])
    ax[0].imshow(M, cmap=SEQ_CMAP, vmin=0, vmax=M.max() * 1.6)
    for (i, j), v in np.ndenumerate(M):
        ax[0].text(j, i, f"{v}", ha="center", va="center", fontsize=13, color=INK)
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels([f"{b} correct", f"{b} wrong"])
    ax[0].set_yticks([0, 1]); ax[0].set_yticklabels([f"{a} correct", f"{a} wrong"]); ax[0].grid(False)
    ax[0].set_title(f"Paired outcomes per clip\nMcNemar exact p = {tests['McNemar exact p']:.2e}")
    fa, fb = tests["fold accuracies " + a], tests["fold accuracies " + b]
    k = np.arange(1, len(fa) + 1)
    for i in range(len(fa)):
        ax[1].plot([i + 1, i + 1], [fb[i], fa[i]], color=INK2, linewidth=1)
    ax[1].scatter(k, fa, s=60, color=color(a), label=a, zorder=3, edgecolor=SURFACE, linewidth=2)
    ax[1].scatter(k, fb, s=60, color=color(b), label=b, zorder=3, edgecolor=SURFACE, linewidth=2)
    ax[1].set_xticks(k); ax[1].set_xticklabels([f"fold {i}" for i in k])
    p = tests["paired t-test p (folds)"]
    ax[1].set_title("Fold-by-fold accuracy" + (f" (paired t-test p = {p:.3g})" if p is not None else ""))
    ax[1].set_ylabel("top-1 accuracy"); ax[1].legend()
    fig.tight_layout(); save(fig, "23_paired_comparison")


def fig_reproducibility(R, ps, original_per_sign_csv, original_metrics_json):
    """The retrained BiGRU vs the original cv1_83signs run that produced 91.5%."""
    if "BiGRU" not in R["models"]:
        return
    orig = pd.read_csv(original_per_sign_csv).set_index("sign")
    om = json.load(open(original_metrics_json))
    d = ps.set_index("sign").join(orig[["accuracy"]].rename(columns={"accuracy": "original"}))
    y, P = oof(R, "BiGRU")
    now = (P.argmax(1) == y).mean()
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color=INK2, linestyle="--", linewidth=1)
    ax.scatter(d.original, d["BiGRU accuracy"], s=22, color=COLORS["BiGRU"], alpha=0.7, edgecolor=SURFACE)
    r = stats.pearsonr(d.original, d["BiGRU accuracy"])
    ax.set_xlabel("per-sign accuracy, original CV run (local, train.py cv)")
    ax.set_ylabel("per-sign accuracy, this Colab re-run")
    ax.set_title(f"BiGRU reproducibility: overall {om['top1']:.3f} → {now:.3f}\nper-sign Pearson r = {r.statistic:.2f}")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
    fig.tight_layout(); save(fig, "24_bigru_reproducibility")
    return {"original_top1": om["top1"], "rerun_top1": float(now), "per_sign_r": float(r.statistic)}


# ------------------------------------------------------------------ previous pose-only ST-GCN
PREV = "ST-GCN pose-only (previous study)"


def prev_load(prev_dir):
    j = lambda p: json.load(open(os.path.join(prev_dir, p)))
    out = {"seeds": j("stgcn_ssl400_test_seed_summary.json"),
           "hist": {s: pd.DataFrame(j(f"stgcn_ssl400_seed{s}_history.json")) for s in (42, 43, 44)},
           "train": {s: j(f"stgcn_ssl400_seed{s}_train_summary.json") for s in (42, 43, 44)},
           "dir": prev_dir}
    return out


def fig_prev_seeds(prev):
    s = prev["seeds"]
    keys = [("accuracy", "Top-1 accuracy"), ("top5_accuracy", "Top-5 accuracy"), ("f1_macro", "Macro F1"),
            ("precision_macro", "Macro precision"), ("recall_macro", "Macro recall"), ("f1_weighted", "Weighted F1")]
    seeds = list(s["seeds"])
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(seeds)
    shades = ["#7fe0cb", "#00b894", "#007a62"]        # one hue (aqua), light -> dark = seed order
    for i, sd in enumerate(seeds):
        ax.bar(np.arange(len(keys)) + (i - 1) * w, [s["seeds"][sd][k] for k, _ in keys], w * 0.92,
               color=shades[i % 3], label=f"seed {sd}")
    for x, (k, _) in enumerate(keys):
        ax.text(x, s[k]["mean"] + 0.03, f"{s[k]['mean']:.3f}±{s[k]['std']:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([n for _, n in keys])
    ax.set_ylim(0, 1.05); ax.grid(axis="x", visible=False); ax.legend(loc="upper right", ncol=3)
    ax.set_title("Previous ST-GCN (pose-only CSV, 121 signs): held-out test set, 3 seeds (mean ± std above)")
    fig.tight_layout(); save(fig, "P01_prev_seed_results")


def fig_prev_history(prev):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    shades = {42: "#7fe0cb", 43: "#00b894", 44: "#007a62"}
    for sd, h in prev["hist"].items():
        ax[0].plot(h.epoch, h.train_loss, color=shades[sd], label=f"seed {sd} train")
        ax[0].plot(h.epoch, h.val_loss, color=shades[sd], linestyle="--", label=f"seed {sd} val")
        ax[1].plot(h.epoch, h.train_accuracy, color=shades[sd], label=f"seed {sd} train")
        ax[1].plot(h.epoch, h.val_accuracy, color=shades[sd], linestyle="--", label=f"seed {sd} val")
        ax[2].plot(h.epoch, h.val_f1_macro, color=shades[sd], label=f"seed {sd}")
        be = prev["train"][sd]["best_epoch"]
        ax[2].axvline(be, color=shades[sd], linestyle=":", linewidth=1)
    ax[0].set_title("Loss (solid train, dashed val)"); ax[1].set_title("Accuracy (solid train, dashed val)")
    ax[2].set_title("Validation macro-F1 (dotted = selected checkpoint)")
    for a in ax:
        a.set_xlabel("epoch")
    ax[0].legend(fontsize=7, ncol=2); ax[2].legend(fontsize=8)
    fig.tight_layout(); save(fig, "P02_prev_learning_curves")


def fig_prev_uncertainty(prev):
    d = prev["dir"]
    methods = ["softmax", "entropy", "temperature_scaling", "mc_dropout"]
    rows = []
    for split in ("val", "test"):
        for m in methods:
            p = os.path.join(d, "uncertainty", f"stgcn_ssl400_seed42_{split}_{m}_summary.json")
            if os.path.exists(p):
                s = json.load(open(p))
                rows.append({"split": split, "method": m, "ECE": s["ece"], "Brier": s["brier"], "AURC": s["aurc"],
                             "Error-detection AUROC": s["auroc_misclassification"], "Accuracy": s["accuracy"]})
    df = pd.DataFrame(rows)
    t = df[df.split == "test"].set_index("method")
    cols = ["ECE", "Brier", "AURC", "Error-detection AUROC"]
    shades = ["#7fe0cb", "#3fcfae", "#00b894", "#007a62"]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for a, c in zip(ax, cols):
        bars = a.bar(range(len(t)), t[c], color=shades[:len(t)], width=0.65)
        for b, v in zip(bars, t[c]):
            a.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        a.set_xticks(range(len(t))); a.set_xticklabels([m.replace("_", "\n") for m in t.index], fontsize=8)
        a.set_title(c + (" (higher better)" if "AUROC" in c else " (lower better)"), fontsize=10)
        a.grid(axis="x", visible=False); a.margins(y=0.15)
    fig.suptitle("Previous ST-GCN: uncertainty methods on the test set (seed 42)", y=1.03)
    fig.tight_layout(); save(fig, "P03_prev_uncertainty_methods")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m, s in zip(methods, shades):
        p = os.path.join(d, "uncertainty", f"stgcn_ssl400_seed42_test_{m}_coverage_risk.json")
        if os.path.exists(p):
            cr = pd.DataFrame(json.load(open(p)))
            ax.plot(cr.coverage, cr.selective_risk, color=s, label=m.replace("_", " "))
    pol = json.load(open(os.path.join(d, "uncertainty", "frozen_policy.json")))
    ax.axhline(pol["target_risk"], color=INK2, linestyle="--", linewidth=1)
    ax.text(0.02, pol["target_risk"] + 0.005, f"target risk {pol['target_risk']:.0%}", fontsize=8, color=INK2)
    ax.set_xlabel("coverage"); ax.set_ylabel("selective risk"); ax.legend()
    ax.set_title(f"Previous ST-GCN: risk–coverage on test\nfrozen policy: {pol['method']}, threshold "
                 f"{pol['threshold']:.3f}")
    fig.tight_layout(); save(fig, "P04_prev_risk_coverage")
    return df


def fig_prev_robustness(prev):
    df = pd.read_csv(os.path.join(prev["dir"], "robustness", "robustness.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(df)); w = 0.4
    ax[0].bar(x - w / 2, df.accuracy, w * 0.92, color="#00b894", label="model top-1 accuracy")
    ax[0].bar(x + w / 2, df.system_accuracy, w * 0.92, color="#007a62", label="system accuracy (auto-accept + top-5 verify)")
    ax[0].set_xticks(x); ax[0].set_xticklabels(df.condition, rotation=30, ha="right")
    ax[0].set_ylim(0, 1.05); ax[0].grid(axis="x", visible=False); ax[0].legend(loc="lower left", fontsize=8)
    ax[0].set_title("Previous ST-GCN: robustness conditions (test set)")
    ax[1].bar(x, df.auto_accept_rate, 0.6, color="#00b894")
    for i, r in df.iterrows():
        ax[1].text(i, r.auto_accept_rate + 0.01, f"{r.selective_risk:.1%}", ha="center", fontsize=7)
    ax[1].set_xticks(x); ax[1].set_xticklabels(df.condition, rotation=30, ha="right")
    ax[1].set_title("Auto-accept rate (label = error rate of accepted)"); ax[1].grid(axis="x", visible=False)
    fig.tight_layout(); save(fig, "P05_prev_robustness")
    return df


def fig_prev_ablation(prev):
    df = pd.read_csv(os.path.join(prev["dir"], "ablation", "ablation_summary.csv"))
    cols = [("test_accuracy", "Test accuracy"), ("test_f1_macro", "Test macro-F1"),
            ("auto_accept_rate", "Auto-accept rate"), ("system_accuracy", "System accuracy")]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(df)); w = 0.8 / len(cols)
    shades = ["#7fe0cb", "#3fcfae", "#00b894", "#007a62"]
    for i, ((c, n), s) in enumerate(zip(cols, shades)):
        v = df[c].values
        ax.bar(x + (i - 1.5) * w, np.nan_to_num(v), w * 0.92, color=s, label=n)
    ax.set_xticks(x); ax.set_xticklabels(df.condition.str.replace("_", " "))
    ax.set_ylim(0, 1.05); ax.grid(axis="x", visible=False); ax.legend(ncol=4, loc="upper left", fontsize=8)
    ax.set_title("Previous ST-GCN: framework ablation (missing bars = not applicable to that condition)")
    fig.tight_layout(); save(fig, "P06_prev_ablation")
    return df


def fig_prev_hitl(prev):
    d = prev["dir"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, s in (("uncertainty", "#00b894"), ("random", INK2)):
        p = os.path.join(d, "hitl_simulation", name, "rounds.csv")
        if not os.path.exists(p):
            continue
        r = pd.read_csv(p)
        ax[0].plot(r["round"], r.test_accuracy, color=s, marker="o", label=f"{name} feedback")
        ax[1].plot(r["round"], r.test_system_accuracy, color=s, marker="o", label=f"{name} feedback")
        ax[2].plot(r["round"], r.forgetting_well_vs_base.fillna(0), color=s, marker="o", label=f"{name} feedback")
        prom = r[r.promoted == True]
        ax[0].scatter(prom["round"], prom.test_accuracy, s=110, facecolor="none", edgecolor=s, linewidth=1.5)
    ax[0].set_title("Test accuracy per round (ring = model promoted)")
    ax[1].set_title("Test system accuracy per round"); ax[2].set_title("Forgetting on well-performing classes")
    for a in ax:
        a.set_xlabel("feedback round"); a.legend(fontsize=8)
    fig.suptitle("Previous ST-GCN: human-in-the-loop simulation (uncertainty-selected vs random feedback)", y=1.03)
    fig.tight_layout(); save(fig, "P07_prev_hitl_rounds")


def fig_prev_continual(prev):
    r = pd.read_csv(os.path.join(prev["dir"], "continual_learning", "forgetting_table.csv"))
    fig, ax = plt.subplots(figsize=(7, 4))
    pairs = [("val_acc", "Val accuracy"), ("val_f1", "Val macro-F1"), ("test_acc", "Test accuracy"), ("test_f1", "Test macro-F1")]
    x = np.arange(len(pairs)); w = 0.38
    b0 = [r[f"{k}_before"].iloc[0] for k, _ in pairs]; b1 = [r[f"{k}_after"].iloc[0] for k, _ in pairs]
    ax.bar(x - w / 2, b0, w * 0.92, color="#7fe0cb", label="before fine-tune")
    ax.bar(x + w / 2, b1, w * 0.92, color="#007a62", label="after replay fine-tune")
    for i in range(len(pairs)):
        ax.text(x[i] + w / 2, b1[i] + 0.01, f"{b1[i] - b0[i]:+.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in pairs]); ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False); ax.legend(loc="lower right")
    ax.set_title(f"Previous ST-GCN: continual-learning round 1 ({int(r.n_replay_samples.iloc[0])} replay samples,\n"
                 f"mean per-class forgetting {r.forgetting_mean_per_class_drop.iloc[0]:.3f})")
    fig.tight_layout(); save(fig, "P08_prev_continual_learning")


def fig_prev_latency(prev):
    L = json.load(open(os.path.join(prev["dir"], "latency_benchmark.json")))
    rows = []
    for dev, v in L["devices"].items():
        for mode, s in v.items():
            rows.append({"device": dev.upper(), "mode": mode.replace("_", " "), "mean_ms": s["mean_ms"], "p95_ms": s["p95_ms"]})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, mode in zip(ax, df["mode"].unique()):
        d = df[df["mode"] == mode]
        bars = a.bar(d.device, d.mean_ms, color="#00b894", width=0.55,
                     yerr=d.p95_ms - d.mean_ms, capsize=4, error_kw={"ecolor": INK2})
        for b, v in zip(bars, d.mean_ms):
            a.text(b.get_x() + b.get_width() / 2, v / 2, f"{v:.1f} ms", ha="center", color=SURFACE, fontsize=9)
        a.set_title(f"{mode} (bar = mean, whisker = p95)"); a.set_ylabel("ms per clip"); a.grid(axis="x", visible=False)
    fig.suptitle("Previous ST-GCN: inference latency", y=1.03)
    fig.tight_layout(); save(fig, "P09_prev_latency")


def fig_prev_confusion(prev, top=30):
    cm = np.load(os.path.join(prev["dir"], "plots", "stgcn_ssl400_seed42_test_confusion_top30.npy"))
    names = json.load(open(os.path.join(prev["dir"], "idx_to_class.json")))
    sup = cm.sum(1)
    idx = np.argsort(-sup)[:top]
    sub = cm[np.ix_(idx, idx)].astype(float)
    sub = sub / np.maximum(sub.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(sub, cmap=SEQ_CMAP, vmin=0, vmax=1)
    lab = [names[str(i)] for i in idx]
    ax.set_xticks(range(top)); ax.set_xticklabels(lab, rotation=90, fontsize=7)
    ax.set_yticks(range(top)); ax.set_yticklabels(lab, fontsize=7); ax.grid(False)
    ax.set_title(f"Previous ST-GCN (seed 42): test confusion, {top} most frequent signs")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); save(fig, "P10_prev_confusion_top30")


def fig_cross_study(R, prev):
    """Headline numbers of all three studies side by side. NOT a controlled comparison:
    the previous model used pose-only CSVs, 121 signs and a 70/10/20 split."""
    s = prev["seeds"]
    rows = [{"model": PREV, "setting": "pose only · 121 signs · held-out test · 3 seeds",
             "Top-1 accuracy": s["accuracy"]["mean"], "Top-5 accuracy": s["top5_accuracy"]["mean"],
             "Macro F1": s["f1_macro"]["mean"], "err": [s["accuracy"]["std"], s["top5_accuracy"]["std"], s["f1_macro"]["std"]]}]
    for m in R["models"]:
        y, P = oof(R, m)
        sm = summary_metrics(y, P)
        rows.append({"model": m, "setting": "pose + hands · 83 signs · 5-fold CV",
                     "Top-1 accuracy": sm["Top-1 accuracy"], "Top-5 accuracy": sm["Top-5 accuracy"],
                     "Macro F1": sm["Macro F1"], "err": [0, 0, 0]})
    keys = ["Top-1 accuracy", "Top-5 accuracy", "Macro F1"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    w = 0.8 / len(rows)
    for i, r in enumerate(rows):
        x = np.arange(len(keys)) + (i - (len(rows) - 1) / 2) * w
        bars = ax.bar(x, [r[k] for k in keys], w * 0.92, color=color(r["model"]),
                      yerr=r["err"], capsize=3, error_kw={"ecolor": INK2}, label=f"{r['model']}  [{r['setting']}]")
        for b, k in zip(bars, keys):
            ax.text(b.get_x() + b.get_width() / 2, r[k] + 0.015, f"{r[k]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys); ax.set_ylim(0, 1.12)
    ax.grid(axis="x", visible=False); ax.legend(fontsize=8, loc="upper left")
    ax.set_title("All models across studies (different data/protocol for the pose-only model: indicative only)")
    fig.tight_layout(); save(fig, "25_cross_study_summary")
    return pd.DataFrame(rows).drop(columns="err")
