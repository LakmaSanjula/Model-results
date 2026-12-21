"""Cross-validation of ONE model at a time (BiGRU = shipped model, unchanged; or ST-GCN).

Protocol (same as train.py cv, which produced the 91.5% figure):
  * 83 signs, 2,484 de-duplicated clips (data/clips.csv, built with train.load_dataset's rules)
  * 5-fold StratifiedKFold(shuffle=True, random_state=SEED); fold k model seed = SEED + k
  * augmentation = train.augment, input cropping/padding = train.make_input logic
  * AdamW + OneCycle, batch 64, label smoothing 0.1, fixed number of epochs, no early stopping
  * the model after the last epoch is evaluated on the held-out fold (out-of-fold predictions)

Each model is trained in its own run (own notebook / Colab session) into
RESULTS_ROOT/<model>/fold_k/. The runs are still paired: same folds, same batch order, and the
augmentation random numbers are seeded per (seed, epoch, clip), so a clip gets the SAME
augmentation in the same epoch for both models.

The held-out fold is also evaluated after every epoch, ONLY to draw learning curves; it never
changes training (no early stopping, no model selection).

After training each fold: deterministic predictions + embeddings, MC Dropout (20 passes),
robustness tests (incl. camera yaw/pitch). Finished folds are skipped on re-run (resume).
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

from features import T, clip_features, fix_length
from stgcn_hands import STGCNHands, graph_features
from train import SignGRU, augment          # the shipped BiGRU and its augmentation, unchanged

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


def model_input(sample, kind, rng=None, perturb=None):
    """Same steps as train.make_input; `kind` picks the BiGRU features or the ST-GCN graph.
    For kind='BiGRU' this returns exactly train.make_input(sample, rng)."""
    _, pose, left, right = sample
    if perturb is not None:
        pose, left, right = perturb(pose, left, right)
    if rng is not None:
        pose, left, right = augment(pose, left, right, rng)
    x = FEATURES[kind](pose, left, right)
    if rng is not None and len(x) > T:
        s = rng.integers(0, len(x) - T + 1)
        return x[s:s + T]
    return fix_length(x)


class ClipSet(torch.utils.data.Dataset):
    def __init__(self, samples, idx, y, kind, seed, train):
        self.samples, self.idx, self.y, self.kind = samples, idx, y, kind
        self.seed, self.train, self.epoch = seed, train, 0

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        rng = np.random.default_rng((self.seed, self.epoch, j)) if self.train else None
        return torch.from_numpy(model_input(self.samples[j], self.kind, rng)), int(self.y[j]), j


def build_model(name, n_classes):
    if name == "BiGRU":
        return SignGRU(n_classes)
    if name == "ST-GCN":
        return STGCNHands(n_classes)
    raise ValueError(name)


def example_input(name, batch=1):
    return torch.zeros(batch, T, 178) if name == "BiGRU" else torch.zeros(batch, T, 65, 6)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict(m, loader, device, name, want_embed=False):
    m.eval()
    feats, h = [], None
    if want_embed:
        mod = dict(m.named_modules())[EMBED_MODULE[name]]
        h = mod.register_forward_pre_hook(lambda _m, a: feats.append(a[0].detach().cpu()))
    P, Y, I = [], [], []
    for x, yb, ib in loader:
        P.append(torch.softmax(m(x.to(device)).float(), 1).cpu()); Y.append(yb); I.append(ib)
    if h is not None:
        h.remove()
    r = {"P": torch.cat(P).numpy(), "y": torch.cat(Y).numpy(), "idx": torch.cat(I).numpy()}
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
def mc_dropout(m, loader, device, passes=20, seed=0):
    """-> {"P_mc": mean softmax over passes, "mi": mutual information (epistemic part)}"""
    torch.manual_seed(seed)
    enable_mc_dropout(m)
    Pm, MI = [], []
    for x, _, _ in loader:
        x = x.to(device)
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
        """Simulated camera-angle change: 3D rotation of all landmarks about the shoulder centre.
        Pose z is MediaPipe's depth (same scale as x); hand z is wrist-relative, so the hand is placed
        at the pose wrist's depth before rotating and made wrist-relative again afterwards."""
        a, b = np.deg2rad(yaw), np.deg2rad(pitch)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        Rm = Rx @ Ry

        def f(p, l, r, rng):
            p, l, r = p.copy(), l.copy(), r.copy()
            c = np.nanmean((p[:, 11, :2] + p[:, 12, :2]) / 2, 0)
            c3 = np.array([c[0], c[1], 0.0])
            for hand, w in ((l, 15), (r, 16)):
                q = hand.copy()
                q[..., 2] = hand[..., 2] + np.nan_to_num(p[:, w, 2])[:, None]      # absolute depth
                hand[...] = (q - c3) @ Rm.T + c3
            p[..., :3] = (p[..., :3] - c3) @ Rm.T + c3
            for hand, w in ((l, 15), (r, 16)):
                hand[..., 2] -= np.nan_to_num(p[:, w, 2])[:, None]                  # back to wrist-relative
            return p, l, r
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
def robustness(m, name, samples, idx, y, device, seed, batch=256):
    """The perturbation random numbers depend only on (seed, condition), so both models are
    tested on identical perturbed clips."""
    m.eval()
    rows = []
    for ci, (group, label, level, fn) in enumerate(perturbations()):
        rng = np.random.default_rng((seed, 999, ci))
        pert = None if fn is None else (lambda p, l, r, _f=fn: _f(p, l, r, rng))
        X = torch.tensor(np.stack([model_input(samples[j], name, None, pert) for j in idx]))
        P = torch.cat([torch.softmax(m(X[i:i + batch].to(device)).float(), 1).cpu()
                       for i in range(0, len(X), batch)]).numpy()
        pred = P.argmax(1)
        rows.append({"model": name, "group": group, "label": label, "level": level,
                     "accuracy": float((pred == y[idx]).mean()),
                     "top5": float((np.argsort(-P, 1)[:, :5] == y[idx][:, None]).any(1).mean()),
                     "mean_confidence": float(P.max(1).mean()), "n": int(len(idx))})
    return rows


# ------------------------------------------------------------------ training
PROTOCOL_KEYS = ("folds", "epochs", "seed", "batch_size", "lr", "weight_decay", "label_smoothing")


def run_cv(cfg, log=print):
    """Train + evaluate ONE model (cfg['model']) with k-fold CV into results_root/<model>/.
    cfg keys: data_dir, results_root, model, folds, epochs, seed, batch_size, lr, weight_decay,
    label_smoothing, num_workers, mc_passes, robustness, eval_every"""
    name = cfg["model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples, meta, classes = load_clips(cfg["data_dir"])
    ci = {c: i for i, c in enumerate(classes)}
    y = np.array([ci[s[0]] for s in samples])
    out_dir = os.path.join(cfg["results_root"], name)
    os.makedirs(out_dir, exist_ok=True)
    cfg_path = os.path.join(out_dir, "config.json")
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        diff = {k: (old.get(k), cfg.get(k)) for k in PROTOCOL_KEYS if old.get(k) != cfg.get(k)}
        if diff:
            raise SystemExit(f"{out_dir} holds results from a different config {diff}. "
                             "Use a new RESULTS_ROOT or delete the old folder.")
    json.dump({**cfg, "classes": classes, "device": device, "n_clips": len(samples)},
              open(cfg_path, "w"), indent=1)
    log(f"{name}: {len(classes)} signs, {len(samples)} clips, device={device}")

    folds = list(StratifiedKFold(cfg["folds"], shuffle=True, random_state=cfg["seed"]).split(y, y))
    fold_of = np.zeros(len(y), int)
    for k, (_, va) in enumerate(folds, 1):
        fold_of[va] = k
    np.save(os.path.join(out_dir, "fold_of_clip.npy"), fold_of)

    for k, (tr, va) in enumerate(folds, 1):
        fdir = os.path.join(out_dir, f"fold_{k}")
        if os.path.exists(os.path.join(fdir, "DONE")):
            log(f"fold {k}: already done, skipping"); continue
        os.makedirs(fdir, exist_ok=True)
        t_fold = time.time()
        torch.manual_seed(cfg["seed"] + k)              # as train.py: seed, then build the model
        m = build_model(name, len(classes)).to(device)
        opt = torch.optim.AdamW(m.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"])
        steps = cfg["epochs"] * ((len(tr) + cfg["batch_size"] - 1) // cfg["batch_size"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps, pct_start=0.1)
        tr_set = ClipSet(samples, tr, y, name, cfg["seed"] + k, True)
        va_set = ClipSet(samples, va, y, name, 0, False)
        tr_loader = torch.utils.data.DataLoader(tr_set, cfg["batch_size"], shuffle=True,
                                                num_workers=cfg["num_workers"],
                                                generator=torch.Generator().manual_seed(cfg["seed"] + k))
        va_loader = torch.utils.data.DataLoader(va_set, 256, num_workers=cfg["num_workers"])
        hist, compute = [], 0.0
        for ep in range(1, cfg["epochs"] + 1):
            tr_set.epoch = ep
            tot = [0.0, 0, 0]
            m.train()
            for xb, yb, _ in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = m(xb)
                loss = nn.functional.cross_entropy(out, yb, label_smoothing=cfg["label_smoothing"])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                if device == "cuda":
                    torch.cuda.synchronize()
                compute += time.perf_counter() - t0
                tot[0] += loss.item() * len(yb); tot[1] += (out.argmax(1) == yb).sum().item(); tot[2] += len(yb)
            if ep % cfg["eval_every"] == 0 or ep == cfg["epochs"]:
                ev = predict(m, va_loader, device, name)
                hist.append({"epoch": ep, "train_loss": tot[0] / tot[2], "train_accuracy": tot[1] / tot[2],
                             "lr": sched.get_last_lr()[0], **epoch_metrics(ev["P"], ev["y"])})
                m.train()
                if ep % 10 == 0 or ep == cfg["epochs"]:
                    log(f"{name} fold {k} epoch {ep}/{cfg['epochs']}  loss {hist[-1]['train_loss']:.3f}  "
                        f"held-out acc {hist[-1]['val_accuracy']:.3f}  ({(time.time() - t_fold) / 60:.1f} min)")

        ev = predict(m, va_loader, device, name, want_embed=True)
        mc = mc_dropout(m, va_loader, device, cfg.get("mc_passes", 20), cfg["seed"] + k)
        np.savez_compressed(os.path.join(fdir, "oof.npz"), **ev, **mc)
        torch.save({"state_dict": m.state_dict(), "classes": classes}, os.path.join(fdir, "model.pt"))
        log(f"{name} fold {k}: held-out accuracy {(ev['P'].argmax(1) == ev['y']).mean():.4f}")
        json.dump(hist, open(os.path.join(fdir, "history.json"), "w"))
        json.dump({"train_compute_seconds": compute, "fold_wall_seconds": time.time() - t_fold,
                   "params": n_params(m)}, open(os.path.join(fdir, "timing.json"), "w"), indent=1)
        if cfg.get("robustness", True):
            log(f"{name} fold {k}: robustness tests ...")
            rows = robustness(m, name, samples, va, y, device, cfg["seed"] + k)
            json.dump(rows, open(os.path.join(fdir, "robustness.json"), "w"), indent=1)
        open(os.path.join(fdir, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        log(f"{name} fold {k} done in {(time.time() - t_fold) / 60:.1f} min")
        del m, opt
        if device == "cuda":
            torch.cuda.empty_cache()
    return samples, meta, classes, y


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


def measure_latency(name, results_root, project_dir, n_classes=83):
    """Latency of one clip (batch 1): CPU with one thread (as in the live app) and GPU if present.
    BiGRU = the shipped model baseline_bigru/final_83signs/model.pt; ST-GCN = its fold-1 weights."""
    path = (os.path.join(project_dir, "baseline_bigru", "final_83signs", "model.pt") if name == "BiGRU"
            else os.path.join(results_root, name, "fold_1", "model.pt"))
    m = build_model(name, n_classes)
    m.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
    n_thr = torch.get_num_threads(); torch.set_num_threads(1)
    out = {"weights": path, "size_mb": os.path.getsize(path) / 1e6,
           "cpu": latency(m, example_input(name), "cpu")}
    torch.set_num_threads(n_thr)
    if torch.cuda.is_available():
        out["gpu"] = latency(m, example_input(name), "cuda")
    return out
