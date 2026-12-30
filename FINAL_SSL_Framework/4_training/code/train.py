#!/usr/bin/env python3
"""Train the sign classifier on extracted landmarks.

  cv     k-fold cross-validation -> per-sign accuracy report (used to prune the vocabulary)
  final  train one model on all data -> model.pt for the live app

Usage:
  python train.py cv    --out runs/cv1
  python train.py final --out runs/final1 --epochs 100
  # unknown-sign training (outlier exposure) with the cosine class-centre output layer:
  python train.py final --out runs/final_oe --head cosine \
      --oe-csv data/unknown_clips.csv --oe-root data/landmarks_unknown --oe-groups data/unknown_groups.json
Runs on CPU or GPU (auto-detected), so it works unchanged on Colab.

Output layer ("head"):
  linear  Linear layer (the shipped model, runs/final_83signs)
  cosine  cosine similarity to one learned centre per sign, times a fixed scale: unknown signs
          that are far from every centre get low scores, and a new sign is one more centre
Outlier exposure (Hendrycks et al., 2019): each training batch also takes a batch of clips of
signs OUTSIDE the vocabulary, and the loss pushes the model's output on them towards the uniform
distribution ("I don't know"), so unknown signs stop getting confident wrong answers.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from features import FEAT_DIM, T, clip_features, fix_length


# ---------------------------------------------------------------- data
def load_dataset(vocab_path, lmk_root, csv_root):
    vocab = json.load(open(vocab_path))
    signs, merge = set(vocab["signs"]), vocab.get("merge", {})
    items = []  # (label, npz path, content hash)
    for dp, _, fns in os.walk(csv_root):
        for f in sorted(fns):
            if not f.endswith(".csv"):
                continue
            rel = os.path.relpath(os.path.join(dp, f), csv_root)
            folder = rel.split(os.sep)[1]
            label = merge.get(folder, folder)
            h = hashlib.md5(open(os.path.join(dp, f), "rb").read()).hexdigest()
            items.append((label, folder, os.path.join(lmk_root, rel[:-4] + ".npz"), h))
    # identical recordings filed under different output labels are ambiguous -> drop all copies;
    # identical recordings under the same label -> keep one
    labels_of = collections.defaultdict(set)
    for label, _, _, h in items:
        labels_of[h].add(label)
    seen, data = set(), []
    for label, folder, path, h in items:
        if label not in signs or len(labels_of[h]) > 1 or h in seen:
            continue
        seen.add(h)
        d = np.load(path)
        data.append((label, d["pose"], d["left_hand"], d["right_hand"]))
    missing = signs - {d[0] for d in data}
    if missing:
        raise SystemExit(f"signs with no data: {sorted(missing)}")
    return data


CAMERA_PROB, CAMERA_YAW, CAMERA_PITCH = 0.7, 20.0, 10.0   # camera-angle augmentation (degrees)
JITTER = 0.003                                            # landmark jitter (image units)


def rotate_3d(pose, left, right, yaw=0.0, pitch=0.0):
    """Simulated camera-angle change: 3D rotation of all landmarks about the shoulder centre.
    Pose z is MediaPipe's depth (same scale as x); hand z is wrist-relative, so the hand is placed
    at the pose wrist's depth before rotating and made wrist-relative again afterwards.
    Works in place and returns the arrays (callers pass copies)."""
    mid = (pose[:, 11, :2] + pose[:, 12, :2]) / 2
    ok = np.isfinite(mid).all(1)
    if not ok.any():
        return pose, left, right                      # no shoulders found: leave the clip unchanged
    c = mid[ok].mean(0)
    a, b = np.deg2rad(yaw), np.deg2rad(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rm = Rx @ Ry
    c3 = np.array([c[0], c[1], 0.0])
    for hand, w in ((left, 15), (right, 16)):
        q = hand.copy()
        q[..., 2] = hand[..., 2] + np.nan_to_num(pose[:, w, 2])[:, None]   # absolute depth
        hand[...] = (q - c3) @ Rm.T + c3
    pose[..., :3] = (pose[..., :3] - c3) @ Rm.T + c3
    for hand, w in ((left, 15), (right, 16)):
        hand[..., 2] -= np.nan_to_num(pose[:, w, 2])[:, None]               # back to wrist-relative
    return pose, left, right


def augment(pose, left, right, rng, camera=True, jitter=JITTER):
    """camera=False and jitter=0.003 reproduce the original training recipe exactly
    (same random numbers), i.e. the shipped runs/final_83signs model."""
    pose, left, right = pose.copy(), left.copy(), right.copy()
    # camera turned left/right (yaw) or up/down (pitch): 3D rotation using MediaPipe depth
    if camera and rng.random() < CAMERA_PROB:
        rotate_3d(pose, left, right, rng.uniform(-CAMERA_YAW, CAMERA_YAW), rng.uniform(-CAMERA_PITCH, CAMERA_PITCH))
    # same random 2D similarity transform for body and hands (camera distance / tilt / position)
    ang = np.deg2rad(rng.uniform(-10, 10)); sc = rng.uniform(0.85, 1.15)
    R = sc * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    shift = rng.uniform(-0.05, 0.05, 2); c = np.array([0.5, 0.5])
    for a in (pose, left, right):
        a[..., :2] = (a[..., :2] - c) @ R.T + c + shift
    # speed change: resample to 80-120% of original length
    F = len(pose); n = int(np.clip(round(F * rng.uniform(0.8, 1.2)), 16, 48))
    src = np.linspace(0, F - 1, n); lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, F - 1)
    w = (src - lo)[:, None, None]
    pose, left, right = [a[lo] * (1 - w) + a[hi] * w for a in (pose, left, right)]  # NaN stays NaN
    # simulate missed hand detections
    for a in (left, right):
        a[rng.random(len(a)) < 0.1] = np.nan
    # small landmark jitter
    for a in (pose, left, right):
        a[..., :2] += rng.normal(0, jitter, a[..., :2].shape)
    return pose, left, right


def make_input(sample, rng=None, aug=None):
    """aug: keyword arguments for augment(), e.g. {"camera": False} for the original recipe."""
    _, pose, left, right = sample
    if rng is not None:
        pose, left, right = augment(pose, left, right, rng, **(aug or {}))
    x = clip_features(pose, left, right)
    if rng is not None and len(x) > T:
        s = rng.integers(0, len(x) - T + 1)
        return x[s:s + T]
    return fix_length(x)


# ---------------------------------------------------------------- model
COS_SCALE = 16.0   # cosine head: logits = COS_SCALE * cos(embedding, sign centre), in [-16, 16]
OE_WEIGHT = 0.5    # weight of the outlier-exposure loss


class CosineHead(nn.Module):
    """One learned centre per sign; logit = scale * cosine(embedding, centre)."""

    def __init__(self, dim, n_classes, scale=COS_SCALE):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.scale = scale

    def forward(self, e):
        return self.scale * nn.functional.normalize(e, dim=1) @ nn.functional.normalize(self.weight, dim=1).T


def oe_loss(logits):
    """Cross-entropy between the model's output and the uniform distribution (outlier exposure)."""
    return -logits.log_softmax(1).mean(1).mean()


class SignGRU(nn.Module):
    def __init__(self, n_classes, feat_dim=FEAT_DIM, hidden=128, head="linear"):
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.inp = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(hidden, hidden, 2, batch_first=True, bidirectional=True, dropout=0.3)
        if head not in ("linear", "cosine"):
            raise ValueError(f"head must be 'linear' or 'cosine', not {head!r}")
        self.head_type = head
        last = nn.Linear(4 * hidden, n_classes) if head == "linear" else CosineHead(4 * hidden, n_classes)
        self.head = nn.Sequential(nn.Dropout(0.4), last)

    def embed(self, x):
        """Clip embedding (B, 4*hidden): the input of the last layer. Used for unknown-sign detection."""
        h, _ = self.gru(self.inp(self.norm(x)))          # (B, T, 2*hidden)
        return torch.cat([h.mean(1), h.max(1).values], 1)  # mean + max pooling over time

    def forward(self, x):
        return self.head(self.embed(x))


def train_model(train, classes, epochs, device, seed, log=None, aug=None, head="linear",
                outliers=None, oe_weight=OE_WEIGHT):
    """outliers: samples of signs outside the vocabulary for outlier exposure (None = off).
    With outliers=None and head='linear' the random numbers are exactly the original recipe's."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    rng_o = np.random.default_rng(seed + 100003)        # outliers get their own stream of random numbers
    ci = {c: i for i, c in enumerate(classes)}
    model = SignGRU(len(classes), head=head).to(device)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
    steps = epochs * ((len(train) + 63) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    y_all = np.array([ci[s[0]] for s in train])
    for ep in range(1, epochs + 1):
        model.train(); order = rng.permutation(len(train)); tot = 0.0
        for i in range(0, len(order), 64):
            b = order[i:i + 64]
            xb = torch.tensor(np.stack([make_input(train[j], rng, aug) for j in b])).to(device)
            yb = torch.tensor(y_all[b]).to(device)
            loss = nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.1)
            if outliers:
                ob = rng_o.integers(0, len(outliers), len(b))
                xo = torch.tensor(np.stack([make_input(outliers[j], rng_o, aug) for j in ob])).to(device)
                loss = loss + oe_weight * oe_loss(model(xo))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        if log and (ep % 20 == 0 or ep == epochs):
            log(f"    epoch {ep}/{epochs} loss {tot / len(train):.3f}")
    return model


def load_outliers(csv_path, root, groups_json=None, group="train_outliers"):
    """Outlier-exposure clips listed in a CSV (columns label, npz) under `root`. With groups_json,
    only the signs of that group (the other groups stay unseen for testing)."""
    keep = None
    if groups_json:
        keep = set(json.load(open(groups_json, encoding="utf-8"))["groups"][group])
    out = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if keep is None or r["label"] in keep:
                d = np.load(os.path.join(root, r["npz"]))
                out.append((r["label"], d["pose"], d["left_hand"], d["right_hand"]))
    return out


@torch.no_grad()
def predict(model, samples, device):
    model.eval()
    x = torch.tensor(np.stack([make_input(s) for s in samples])).to(device)
    return torch.softmax(model(x), 1).cpu().numpy()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "final"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default="vocabulary.json")
    ap.add_argument("--landmarks", default="Dataset - Landmarks")
    ap.add_argument("--csv", default="Dataset - MP - CSV", help="only used to detect duplicate recordings")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-camera-aug", action="store_true",
                    help="original recipe without yaw/pitch augmentation (reproduces runs/final_83signs)")
    ap.add_argument("--jitter", type=float, default=JITTER, help="landmark jitter in training (image units)")
    ap.add_argument("--head", choices=["linear", "cosine"], default="linear", help="output layer (see the docstring)")
    ap.add_argument("--oe-csv", help="outlier-exposure clips (CSV with label, npz); off if not given")
    ap.add_argument("--oe-root", help="folder the --oe-csv npz paths are relative to")
    ap.add_argument("--oe-groups", help="unknown_groups.json: use only its train_outliers signs")
    ap.add_argument("--oe-weight", type=float, default=OE_WEIGHT)
    a = ap.parse_args()
    aug = {"camera": not a.no_camera_aug, "jitter": a.jitter}
    outliers = load_outliers(a.oe_csv, a.oe_root, a.oe_groups) if a.oe_csv else None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count())
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    data = load_dataset(a.vocab, a.landmarks, a.csv)
    classes = sorted({d[0] for d in data})
    y = np.array([d[0] for d in data])
    log(f"{a.mode}: {len(classes)} signs, {len(data)} clips, device={device}, augmentation={aug}, head={a.head}"
        + (f", outlier exposure: {len(outliers)} clips, weight {a.oe_weight}" if outliers else ""))
    fit = dict(head=a.head, outliers=outliers, oe_weight=a.oe_weight)
    t0 = time.time()

    if a.mode == "cv":
        from sklearn.model_selection import StratifiedKFold
        P = np.zeros((len(data), len(classes)), np.float32)
        for k, (tr, va) in enumerate(StratifiedKFold(a.folds, shuffle=True, random_state=a.seed).split(y, y), 1):
            log(f"fold {k}/{a.folds}  ({(time.time() - t0) / 60:.1f} min elapsed)")
            m = train_model([data[i] for i in tr], classes, a.epochs, device, a.seed + k, log, aug, **fit)
            P[va] = predict(m, [data[i] for i in va], device)
            log(f"  fold {k} accuracy {(P[va].argmax(1) == np.searchsorted(classes, y[va])).mean():.3f}")
        yi = np.searchsorted(classes, y); pred = P.argmax(1)
        top5 = (np.argsort(-P, 1)[:, :5] == yi[:, None]).any(1).mean()
        log(f"OVERALL top1 {(pred == yi).mean():.3f}  top5 {top5:.3f}  ({(time.time() - t0) / 60:.1f} min)")
        rows = []
        for i, c in enumerate(classes):
            s = yi == i
            conf = collections.Counter(classes[j] for j in pred[s] if j != i).most_common(3)
            rows.append({"sign": c, "clips": int(s.sum()), "accuracy": round(float((pred[s] == i).mean()), 3),
                         "precision": round(float((yi[pred == i] == i).mean()) if (pred == i).any() else 0.0, 3),
                         "confused_with": "; ".join(f"{n} ({k})" for n, k in conf)})
        rows.sort(key=lambda r: r["accuracy"])
        with open(os.path.join(a.out, "per_sign.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
        json.dump({"top1": float((pred == yi).mean()), "top5": float(top5), "signs": len(classes),
                   "clips": len(data), "epochs": a.epochs, "folds": a.folds},
                  open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    else:
        m = train_model(data, classes, a.epochs, device, a.seed, log, aug, **fit)
        torch.save({"state_dict": m.cpu().state_dict(), "classes": classes, "feat_dim": FEAT_DIM, "T": T,
                    "augmentation": aug, "head": a.head,
                    "oe": {"clips": len(outliers), "weight": a.oe_weight} if outliers else None},
                   os.path.join(a.out, "model.pt"))
        log(f"saved {os.path.join(a.out, 'model.pt')} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
