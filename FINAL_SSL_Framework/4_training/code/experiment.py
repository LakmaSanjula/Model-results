"""Cross-validation of ONE model run at a time: BiGRU (the shipped model), BiGRU-OE (cosine output
layer + outlier exposure, the proposed model) or ST-GCN (second model for the veto).

Protocol (same as train.py cv, which produced the 91.5 % figure):
  * 83 signs, 2,484 de-duplicated clips (data/clips.csv, built with train.load_dataset's rules)
  * 5-fold StratifiedKFold(shuffle=True, random_state=SEED); fold k model seed = SEED + k
  * augmentation = train.augment, input cropping/padding = train.make_input logic
  * AdamW + OneCycle, batch 64, label smoothing 0.1, fixed number of epochs, no early stopping
  * the model after the last epoch is evaluated on the held-out fold (out-of-fold predictions)

Every run goes to RESULTS_ROOT/<run_name>/fold_k/. Runs are paired: same folds, same batch order,
and the augmentation random numbers are seeded per (seed, epoch, clip), so a clip gets the SAME
augmentation in the same epoch in every run. The held-out fold is also scored every eval_every
epochs, ONLY for learning curves (no early stopping, no model selection).

After training each fold, saved in fold_k/oof.npz:
  P, L, emb, y, idx    held-out known clips: probabilities, logits, embeddings, labels, clip index
  P_mc, mi             MC Dropout (20 passes): mean probabilities, mutual information
  emb_tr, idx_tr       embeddings of the fold's TRAINING clips (no augmentation): sign centres, knn bank
  Lu, emb_u            logits and embeddings of ALL unknown-sign clips (data/unknown_clips.csv)
plus model.pt, history.json, timing.json, robustness.json (incl. camera yaw/pitch). Finished folds
are skipped on re-run (resume after a Colab disconnect).

Optional cfg keys (missing = the original runs in results/cv5_e80_seed0):
  camera_aug    True = also train with yaw +-20 deg / pitch +-10 deg camera-angle augmentation
  jitter        landmark jitter of the training augmentation (default 0.003)
  stgcn_streams ST-GCN input streams (default joint, velocity, bone)
  head          BiGRU output layer: "linear" (shipped) or "cosine" (class-centre layer)
  oe            True = outlier exposure with the unknown signs of oe_groups (default train_outliers)
  oe_weight     weight of the outlier-exposure loss (default 0.5)
  run_name      results sub-folder (default = model)
"""
from __future__ import annotations

import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from features import FEAT_DIM, T, clip_features, fix_length
from stgcn_hands import STGCNHands, graph_features
from train import OE_WEIGHT, SignGRU, augment, oe_loss, rotate_3d

MODELS = ("BiGRU", "ST-GCN")
EMBED_MODULE = {"BiGRU": "head", "ST-GCN": "fc"}   # embedding = input of this module
FEATURES = {"BiGRU": clip_features, "ST-GCN": graph_features}


# ------------------------------------------------------------------ data
def load_clips(data_dir):
    """-> samples [(label, pose, left, right)], meta rows, sorted class list."""
    meta, samples = [], []
    with open(os.path.join(data_dir, "clips.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = np.load(os.path.join(data_dir, "landmarks", r["npz"]))
            samples.append((r["label"], d["pose"], d["left_hand"], d["right_hand"]))
            meta.append(r)
    classes = sorted({s[0] for s in samples})
    return samples, meta, classes


def load_unknown(data_dir):
    """Clips of the 299 signs OUTSIDE the vocabulary -> samples, meta rows (label, category, group).
    group (data/unknown_groups.json, split by sign): train_outliers = outlier exposure in training,
    stream = HITL stream + choosing the unknown-score method, test = only for reporting."""
    path = os.path.join(data_dir, "unknown_clips.csv")
    if not os.path.exists(path):
        return [], []
    groups = json.load(open(os.path.join(data_dir, "unknown_groups.json"), encoding="utf-8"))["groups"]
    group_of = {s: g for g, signs in groups.items() for s in signs}
    meta, samples = [], []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = np.load(os.path.join(data_dir, "landmarks_unknown", r["npz"]))
            samples.append((r["label"], d["pose"], d["left_hand"], d["right_hand"]))
            meta.append({**r, "group": group_of[r["label"]]})
    return samples, meta


def model_input(sample, kind, rng=None, perturb=None, aug=None):
    """Same steps as train.make_input; `kind` picks the BiGRU features or the ST-GCN graph.
    For kind='BiGRU' this returns exactly train.make_input(sample, rng, aug).
    aug: keyword arguments for train.augment (camera, jitter)."""
    _, pose, left, right = sample
    if perturb is not None:
        pose, left, right = perturb(pose, left, right)
    if rng is not None:
        pose, left, right = augment(pose, left, right, rng, **(aug or {}))
    x = FEATURES[kind](pose, left, right)
    if rng is not None and len(x) > T:
        s = rng.integers(0, len(x) - T + 1)
        return x[s:s + T]
    return fix_length(x)


def inputs(samples, kind, idx=None):
    """Deterministic (no augmentation) model inputs of samples[idx] as one tensor."""
    idx = range(len(samples)) if idx is None else idx
    return torch.from_numpy(np.stack([model_input(samples[j], kind) for j in idx]))


class ClipSet(torch.utils.data.Dataset):
    """Augmented training clips; the random numbers depend only on (seed, epoch, clip index)."""

    def __init__(self, samples, idx, y, kind, seed, train, aug=None):
        self.samples, self.idx, self.y, self.kind = samples, idx, y, kind
        self.seed, self.train, self.epoch, self.aug = seed, train, 0, aug

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        rng = np.random.default_rng((self.seed, self.epoch, j)) if self.train else None
        label = -1 if self.y is None else int(self.y[j])
        return torch.from_numpy(model_input(self.samples[j], self.kind, rng, aug=self.aug)), label, j


def build_model(name, n_classes, streams=None, head="linear"):
    if name == "BiGRU":
        return SignGRU(n_classes, head=head or "linear")
    if name == "ST-GCN":
        if head not in (None, "linear"):
            raise ValueError("the ST-GCN has a linear output layer only")
        return STGCNHands(n_classes, streams=tuple(streams)) if streams else STGCNHands(n_classes)
    raise ValueError(name)


def load_model(path):
    """A model saved by run_cv (fold_k/model.pt) or train_final (app format) -> (model, checkpoint)."""
    ck = torch.load(path, map_location="cpu")
    m = build_model(ck.get("model", "BiGRU"), len(ck["classes"]), ck.get("streams"), ck.get("head", "linear"))
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


def example_input(name, batch=1):
    return torch.zeros(batch, T, FEAT_DIM) if name == "BiGRU" else torch.zeros(batch, T, 65, 6)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def aug_of(cfg):
    return {"camera": bool(cfg.get("camera_aug", LEGACY_DEFAULTS["camera_aug"])),
            "jitter": float(cfg.get("jitter", LEGACY_DEFAULTS["jitter"]))}


def device_of():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict(m, X, device, name, want_embed=False, batch=256):
    """-> {"L": logits, "P": softmax, "emb": embeddings (if want_embed)} for the input tensor X."""
    m.eval()
    feats, h = [], None
    if want_embed:
        mod = dict(m.named_modules())[EMBED_MODULE[name]]
        h = mod.register_forward_pre_hook(lambda _m, a: feats.append(a[0].detach().float().cpu()))
    L = []
    for i in range(0, len(X), batch):
        L.append(m(X[i:i + batch].to(device)).float().cpu())
    if h is not None:
        h.remove()
    L = torch.cat(L)
    r = {"L": L.numpy(), "P": torch.softmax(L, 1).numpy()}
    if want_embed:
        r["emb"] = torch.cat(feats).numpy()
    return r


def enable_mc_dropout(model):
    """Eval mode (BatchNorm/LayerNorm frozen) but every dropout active, incl. the GRU's
    between-layer dropout, which PyTorch only applies while the GRU module is in train mode."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.GRU)):
            mod.train()


@torch.no_grad()
def mc_dropout(m, X, device, passes=20, seed=0, batch=256):
    """-> {"P_mc": mean softmax over passes, "mi": mutual information (epistemic part)}"""
    torch.manual_seed(seed)
    enable_mc_dropout(m)
    Pm, MI = [], []
    for i in range(0, len(X), batch):
        x = X[i:i + batch].to(device)
        S = torch.stack([torch.softmax(m(x).float(), 1) for _ in range(passes)])   # (passes, B, C)
        mean = S.mean(0)
        H = -(mean * torch.log(mean + 1e-12)).sum(1)
        EH = -(S * torch.log(S + 1e-12)).sum(2).mean(0)
        Pm.append(mean.cpu()); MI.append((H - EH).cpu())
    m.eval()
    return {"P_mc": torch.cat(Pm).numpy(), "mi": torch.cat(MI).numpy()}


def epoch_metrics(P, y):
    pred = P.argmax(1)
    return {"val_loss": float(-np.log(P[np.arange(len(y)), y] + 1e-12).mean()),
            "val_accuracy": float((pred == y).mean()),
            "val_top5": float((np.argsort(-P, 1)[:, :5] == y[:, None]).any(1).mean()),
            "val_f1_macro": float(f1_score(y, pred, average="macro", zero_division=0))}


# ------------------------------------------------------------------ robustness
def _resample(a, n):
    F = len(a); src = np.linspace(0, F - 1, n); lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, F - 1); w = (src - lo).reshape(-1, *([1] * (a.ndim - 1)))
    return a[lo] * (1 - w) + a[hi] * w


def perturbations():
    """(group, level label, numeric level, fn(pose,left,right,rng)). Applied to raw landmarks
    of held-out clips only."""
    def noise(s):
        def f(p, l, r, rng):
            p, l, r = p.copy(), l.copy(), r.copy()
            for a in (p, l, r):
                a[..., :2] += rng.normal(0, s, a[..., :2].shape)
            return p, l, r
        return f

    def rotate(deg):
        def f(p, l, r, rng):
            t = np.deg2rad(deg); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            p, l, r = p.copy(), l.copy(), r.copy()
            for a in (p, l, r):
                a[..., :2] = (a[..., :2] - 0.5) @ R.T + 0.5
            return p, l, r
        return f

    def camera(yaw=0.0, pitch=0.0):
        """Simulated camera-angle change: train.rotate_3d (3D rotation about the shoulder centre),
        the same function the camera-angle training augmentation uses."""
        def f(p, l, r, rng):
            return rotate_3d(p.copy(), l.copy(), r.copy(), yaw, pitch)
        return f

    def scale(s):
        def f(p, l, r, rng):
            p, l, r = p.copy(), l.copy(), r.copy()
            for a in (p, l, r):
                a[..., :2] = (a[..., :2] - 0.5) * s + 0.5
            return p, l, r
        return f

    def speed(k):
        def f(p, l, r, rng):
            n = max(4, int(round(len(p) / k)))
            return _resample(p, n), _resample(l, n), _resample(r, n)
        return f

    def hand_drop(q):
        def f(p, l, r, rng):
            l, r = l.copy(), r.copy()
            for a in (l, r):
                a[rng.random(len(a)) < q] = np.nan
            return p, l, r
        return f

    def frame_drop(q):
        def f(p, l, r, rng):
            keep = np.sort(rng.permutation(len(p))[:max(4, int(round(len(p) * (1 - q))))])
            return p[keep], l[keep], r[keep]
        return f

    out = [("clean", "clean", 0, None)]
    out += [("Camera yaw (° turn left/right)", f"{d}°", d, camera(yaw=d)) for d in (15, 30, 45, 60)]
    out += [("Camera pitch (° up/down)", f"{d}°", d, camera(pitch=d)) for d in (10, 20, 30, 45)]
    out += [("In-plane rotation (°)", f"{d}°", d, rotate(d)) for d in (10, 20, 30, 45)]
    out += [("Scale (camera distance)", f"×{s}", s, scale(s)) for s in (0.6, 0.8, 1.2, 1.4)]
    out += [("Gaussian jitter (σ, image units)", f"{s}", s, noise(s)) for s in (0.005, 0.01, 0.02, 0.04)]
    out += [("Signing speed", f"×{k}", k, speed(k)) for k in (0.6, 0.8, 1.25, 1.5)]
    out += [("Missed hand detections (fraction of frames)", f"{q:.0%}", q, hand_drop(q))
            for q in (0.2, 0.4, 0.6, 1.0)]
    out += [("Dropped frames (fraction)", f"{q:.0%}", q, frame_drop(q)) for q in (0.2, 0.4, 0.6)]
    return out


@torch.no_grad()
def robustness(m, name, samples, idx, y, device, seed, batch=256, run_name=None):
    """The perturbation random numbers depend only on (seed, condition), so all runs are
    tested on identical perturbed clips. name = model kind; run_name = label in the results."""
    m.eval()
    rows = []
    for ci, (group, label, level, fn) in enumerate(perturbations()):
        rng = np.random.default_rng((seed, 999, ci))
        pert = None if fn is None else (lambda p, l, r, _f=fn: _f(p, l, r, rng))
        X = torch.tensor(np.stack([model_input(samples[j], name, None, pert) for j in idx]))
        P = torch.cat([torch.softmax(m(X[i:i + batch].to(device)).float(), 1).cpu()
                       for i in range(0, len(X), batch)]).numpy()
        pred = P.argmax(1)
        rows.append({"model": run_name or name, "group": group, "label": label, "level": level,
                     "accuracy": float((pred == y[idx]).mean()),
                     "top5": float((np.argsort(-P, 1)[:, :5] == y[idx][:, None]).any(1).mean()),
                     "mean_confidence": float(P.max(1).mean()), "n": int(len(idx))})
    return rows


# ------------------------------------------------------------------ training
def fit(name, samples, train_idx, y, n_classes, cfg, seed, outliers=None, model=None, epochs=None,
        lr=None, eval_fn=None, log=None, tag=""):
    """Train a new model (model=None) or fine-tune `model` on samples[train_idx] with labels y.

    outliers: samples of signs outside the vocabulary; each batch of known clips is joined by an
              equal-size batch of augmented outlier clips whose output is pushed towards the
              uniform distribution (outlier exposure, weight cfg['oe_weight']). None = off.
    eval_fn(model) -> dict, called every cfg['eval_every'] epochs for learning curves only.
    Returns (model, history, training compute seconds)."""
    device = device_of()
    epochs, lr = epochs or cfg["epochs"], lr or cfg["lr"]
    aug, bs, nw = aug_of(cfg), cfg["batch_size"], cfg.get("num_workers", 0)
    if model is None:
        torch.manual_seed(seed)                     # as train.py: seed, then build the model
        model = build_model(name, n_classes, cfg.get("stgcn_streams") if name == "ST-GCN" else None,
                            cfg.get("head", "linear"))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=cfg["weight_decay"])
    per_epoch = (len(train_idx) + bs - 1) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * per_epoch, pct_start=0.1)
    tr_set = ClipSet(samples, train_idx, y, name, seed, True, aug)
    tr_loader = torch.utils.data.DataLoader(tr_set, bs, shuffle=True, num_workers=nw,
                                            generator=torch.Generator().manual_seed(seed))
    o_set = o_loader = None
    if outliers:
        o_set = ClipSet(outliers, np.arange(len(outliers)), None, name, seed + 7919, True, aug)
        o_sampler = torch.utils.data.RandomSampler(o_set, replacement=True, num_samples=per_epoch * bs,
                                                   generator=torch.Generator().manual_seed(seed + 7919))
        o_loader = torch.utils.data.DataLoader(o_set, bs, sampler=o_sampler, num_workers=nw)
    w_oe = float(cfg.get("oe_weight", OE_WEIGHT))
    hist, compute, t_start = [], 0.0, time.time()
    for ep in range(1, epochs + 1):
        tr_set.epoch = ep
        if o_set is not None:
            o_set.epoch = ep
        o_iter = iter(o_loader) if o_loader is not None else None
        tot = [0.0, 0, 0, 0.0]                      # loss sum, correct, n, OE loss sum
        model.train()
        for xb, yb, _ in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            xo = next(o_iter)[0].to(device) if o_iter is not None else None
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if xo is None:
                out = model(xb)
                ce = nn.functional.cross_entropy(out, yb, label_smoothing=cfg["label_smoothing"])
                loss, l_oe = ce, 0.0
            else:                                   # one forward pass (BatchNorm sees both)
                both = model(torch.cat([xb, xo]))
                out = both[:len(xb)]
                ce = nn.functional.cross_entropy(out, yb, label_smoothing=cfg["label_smoothing"])
                l_oe = oe_loss(both[len(xb):])
                loss = ce + w_oe * l_oe
                l_oe = l_oe.item()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if device == "cuda":
                torch.cuda.synchronize()
            compute += time.perf_counter() - t0
            # train_loss = the cross-entropy part only, comparable between runs with and without OE
            tot[0] += ce.item() * len(yb); tot[1] += (out.argmax(1) == yb).sum().item()
            tot[2] += len(yb); tot[3] += l_oe * len(yb)
        if eval_fn is not None and (ep % cfg.get("eval_every", 1) == 0 or ep == epochs):
            row = {"epoch": ep, "train_loss": tot[0] / tot[2], "train_accuracy": tot[1] / tot[2],
                   "lr": sched.get_last_lr()[0], **eval_fn(model)}
            if outliers:
                row["train_oe_loss"] = tot[3] / tot[2]
            hist.append(row)
            model.train()
            if log and (ep % 10 == 0 or ep == epochs):
                log(f"{tag} epoch {ep}/{epochs}  loss {row['train_loss']:.3f}  "
                    f"held-out acc {row.get('val_accuracy', float('nan')):.3f}  ({(time.time() - t_start) / 60:.1f} min)")
        elif eval_fn is None and log and (ep % 20 == 0 or ep == epochs):
            log(f"{tag} epoch {ep}/{epochs}  loss {tot[0] / tot[2]:.3f}  ({(time.time() - t_start) / 60:.1f} min)")
    return model, hist, compute


PROTOCOL_KEYS = ("model", "folds", "epochs", "seed", "batch_size", "lr", "weight_decay", "label_smoothing",
                 "camera_aug", "jitter", "stgcn_streams", "head", "oe", "oe_weight", "oe_groups")
# values of the newer keys in runs made before they existed (results/cv5_e80_seed0)
LEGACY_DEFAULTS = {"camera_aug": False, "jitter": 0.003, "stgcn_streams": None, "head": "linear",
                   "oe": False, "oe_weight": OE_WEIGHT, "oe_groups": ["train_outliers"]}


def outlier_samples(cfg, unknown, unknown_meta):
    if not cfg.get("oe"):
        return None
    groups = set(cfg.get("oe_groups") or LEGACY_DEFAULTS["oe_groups"])
    out = [s for s, r in zip(unknown, unknown_meta) if r["group"] in groups]
    if not out:
        raise SystemExit("outlier exposure needs data/unknown_clips.csv + data/landmarks_unknown")
    return out


def run_cv(cfg, log=print):
    """Train + evaluate ONE run (cfg['model'] with cfg's options) with k-fold CV into
    results_root/<run_name>/. cfg keys: data_dir, results_root, model, folds, epochs, seed,
    batch_size, lr, weight_decay, label_smoothing, num_workers, mc_passes, robustness, eval_every
    + the optional keys of the module docstring."""
    name = cfg["model"]
    run = cfg.get("run_name") or name
    streams = cfg.get("stgcn_streams") if name == "ST-GCN" else None
    device = device_of()
    samples, meta, classes = load_clips(cfg["data_dir"])
    unknown, unknown_meta = load_unknown(cfg["data_dir"])
    outliers = outlier_samples(cfg, unknown, unknown_meta)
    ci = {c: i for i, c in enumerate(classes)}
    y = np.array([ci[s[0]] for s in samples])
    out_dir = os.path.join(cfg["results_root"], run)
    os.makedirs(out_dir, exist_ok=True)
    cfg_path = os.path.join(out_dir, "config.json")
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))

        def val(d, k):
            return d.get(k, LEGACY_DEFAULTS.get(k))
        diff = {k: (val(old, k), val(cfg, k)) for k in PROTOCOL_KEYS if val(old, k) != val(cfg, k)}
        if diff:
            raise SystemExit(f"{out_dir} holds results from a different config {diff}. "
                             "Use a new RESULTS_ROOT / run_name or delete the old folder.")
    json.dump({**cfg, "classes": classes, "device": device, "n_clips": len(samples),
               "n_unknown_clips": len(unknown), "n_outlier_clips": len(outliers or [])},
              open(cfg_path, "w"), indent=1)
    log(f"{run} ({name}): {len(classes)} signs, {len(samples)} clips, device={device}, augmentation={aug_of(cfg)}"
        + (f", streams={streams}" if streams else "") + f", head={cfg.get('head', 'linear')}"
        + (f", outlier exposure: {len(outliers)} clips of {len({s[0] for s in outliers})} unknown signs, "
           f"weight {cfg.get('oe_weight', OE_WEIGHT)}" if outliers else ""))

    folds = list(StratifiedKFold(cfg["folds"], shuffle=True, random_state=cfg["seed"]).split(y, y))
    fold_of = np.zeros(len(y), int)
    for k, (_, va) in enumerate(folds, 1):
        fold_of[va] = k
    np.save(os.path.join(out_dir, "fold_of_clip.npy"), fold_of)
    if all(os.path.exists(os.path.join(out_dir, f"fold_{k}", "DONE")) for k in range(1, len(folds) + 1)):
        log(f"{run}: all folds already done"); return samples, meta, classes, y

    X_all = inputs(samples, name)                    # deterministic inputs, built once
    X_u = inputs(unknown, name) if unknown else None
    for k, (tr, va) in enumerate(folds, 1):
        fdir = os.path.join(out_dir, f"fold_{k}")
        if os.path.exists(os.path.join(fdir, "DONE")):
            log(f"fold {k}: already done, skipping"); continue
        os.makedirs(fdir, exist_ok=True)
        t_fold = time.time()
        X_va = X_all[va]
        m, hist, compute = fit(name, samples, tr, y, len(classes), cfg, cfg["seed"] + k, outliers,
                               eval_fn=lambda mm: epoch_metrics(predict(mm, X_va, device, name)["P"], y[va]),
                               log=log, tag=f"{run} fold {k}")
        ev = predict(m, X_va, device, name, want_embed=True)
        mc = mc_dropout(m, X_va, device, cfg.get("mc_passes", 20), cfg["seed"] + k)
        tr_out = predict(m, X_all[tr], device, name, want_embed=True)
        extra = {"emb_tr": tr_out["emb"].astype(np.float16), "idx_tr": tr}
        if X_u is not None:
            u = predict(m, X_u, device, name, want_embed=True)
            extra.update(Lu=u["L"], emb_u=u["emb"].astype(np.float16))
        np.savez_compressed(os.path.join(fdir, "oof.npz"), P=ev["P"], L=ev["L"], emb=ev["emb"], y=y[va],
                            idx=va, **mc, **extra)
        torch.save({"state_dict": m.state_dict(), "classes": classes, "model": name, "streams": streams,
                    "head": cfg.get("head", "linear")}, os.path.join(fdir, "model.pt"))
        msg = f"{run} fold {k}: held-out accuracy {(ev['P'].argmax(1) == y[va]).mean():.4f}"
        if X_u is not None:
            msg += f" | mean max-probability known {ev['P'].max(1).mean():.3f} vs unknown {u['P'].max(1).mean():.3f}"
        log(msg)
        json.dump(hist, open(os.path.join(fdir, "history.json"), "w"))
        json.dump({"train_compute_seconds": compute, "fold_wall_seconds": time.time() - t_fold,
                   "params": n_params(m)}, open(os.path.join(fdir, "timing.json"), "w"), indent=1)
        if cfg.get("robustness", True):
            log(f"{run} fold {k}: robustness tests ...")
            rows = robustness(m, name, samples, va, y, device, cfg["seed"] + k, run_name=run)
            json.dump(rows, open(os.path.join(fdir, "robustness.json"), "w"), indent=1)
        open(os.path.join(fdir, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        log(f"{run} fold {k} done in {(time.time() - t_fold) / 60:.1f} min")
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
    return samples, meta, classes, y


def train_final(cfg, out_path, log=print):
    """Deployed model: trained on ALL 2,484 clips with the CV run's recipe (experiment.fit, the same
    function the CV folds used), saved in the live app's format (runs/<name>/model.pt):
    BiGRU / BiGRU-OE for recognition, ST-GCN for the veto."""
    if os.path.exists(out_path):
        log(f"{out_path} exists - skipping (delete it to retrain)"); return out_path
    name = cfg["model"]
    samples, _, classes = load_clips(cfg["data_dir"])
    unknown, unknown_meta = load_unknown(cfg["data_dir"])
    outliers = outlier_samples(cfg, unknown, unknown_meta)
    ci = {c: i for i, c in enumerate(classes)}
    y = np.array([ci[s[0]] for s in samples])
    log(f"final {cfg.get('run_name') or name}: {len(classes)} signs, {len(samples)} clips, {cfg['epochs']} epochs, "
        f"augmentation={aug_of(cfg)}, head={cfg.get('head', 'linear')}, outliers={len(outliers or [])}")
    t0 = time.time()
    m, _, _ = fit(name, samples, np.arange(len(samples)), y, len(classes), cfg, cfg["seed"], outliers,
                  log=log, tag="final")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save({"state_dict": m.cpu().state_dict(), "classes": classes, "model": name,
                "feat_dim": FEAT_DIM, "T": T, "augmentation": aug_of(cfg), "head": cfg.get("head", "linear"),
                "streams": cfg.get("stgcn_streams") if name == "ST-GCN" else None,
                "oe": {"clips": len(outliers), "weight": float(cfg.get("oe_weight", OE_WEIGHT)),
                       "groups": cfg.get("oe_groups") or LEGACY_DEFAULTS["oe_groups"]} if outliers else None,
                "recipe": {k: cfg.get(k) for k in PROTOCOL_KEYS}}, out_path)
    log(f"saved {out_path} ({(time.time() - t0) / 60:.1f} min)")
    return out_path


# ------------------------------------------------------------------ latency
@torch.no_grad()
def latency(model, example, device, n=200, warmup=20):
    model.eval().to(device); x = example.to(device)
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(n):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter(); model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    model.cpu()
    return {"mean_ms": float(ts.mean()), "p50_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}


def measure_latency(run, results_root, path=None):
    """Latency of one clip (batch 1): CPU with one thread (as in the live app) and GPU if present.
    Weights: `path` (e.g. the final model) or the run's fold-1 model."""
    path = path or os.path.join(results_root, run, "fold_1", "model.pt")
    m, ck = load_model(path)
    name = ck.get("model", "BiGRU")
    n_thr = torch.get_num_threads(); torch.set_num_threads(1)
    out = {"weights": path, "size_mb": os.path.getsize(path) / 1e6,
           "cpu": latency(m, example_input(name), "cpu")}
    torch.set_num_threads(n_thr)
    if torch.cuda.is_available():
        out["gpu"] = latency(m, example_input(name), "cuda")
    return out
