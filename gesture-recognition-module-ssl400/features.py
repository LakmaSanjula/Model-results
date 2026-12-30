"""Landmark -> model-input features. Shared by training and the live app,
so both compute inputs exactly the same way.

Inputs per clip (F frames, NaN where MediaPipe found nothing):
    pose  (F, 33, 4)  x, y, z, visibility   (image-normalised coords)
    left  (F, 21, 3)  x, y, z
    right (F, 21, 3)  x, y, z
Output: (T, FEAT_DIM) float32, T = 32 frames (3.2 s at 10 fps).
"""
import numpy as np

T = 32            # frames per clip the model sees
FPS = 10          # frame rate the dataset videos (and the live app) use
N_BODY = 23       # upper-body pose landmarks 0..22 (legs ignored)
FEAT_DIM = N_BODY * 2 + 2 * (21 * 3 + 2 + 1)   # 178


def _interp_nan(a, max_gap=None):
    """Linearly fill NaN frames over time. Returns (filled, present_mask).
    If max_gap is set, only gaps up to that many frames are filled."""
    F = a.shape[0]
    pres = ~np.isnan(a.reshape(F, -1)).any(1)
    out = np.nan_to_num(a.copy())
    if pres.sum() == 0:
        return out, pres
    idx = np.arange(F)
    flat = a.reshape(F, -1)
    filled = np.stack([np.interp(idx, idx[pres], flat[pres, k]) for k in range(flat.shape[1])], 1)
    filled = filled.reshape(a.shape)
    if max_gap is None:
        return filled.astype(np.float32), np.ones(F, bool)
    # find gaps and only fill the short interior ones
    fill = pres.copy()
    i = 0
    while i < F:
        if not pres[i]:
            j = i
            while j < F and not pres[j]:
                j += 1
            if i > 0 and j < F and (j - i) <= max_gap:
                fill[i:j] = True
            i = j
        else:
            i += 1
    out[fill] = filled[fill]
    out[~fill] = 0
    return out.astype(np.float32), fill


def fix_length(x, length=T):
    """Centre-crop or edge-pad (repeat first/last frame) to `length` frames."""
    F = x.shape[0]
    if F >= length:
        s = (F - length) // 2
        return x[s:s + length]
    before = (length - F) // 2
    after = length - F - before
    return np.concatenate([np.repeat(x[:1], before, 0), x, np.repeat(x[-1:], after, 0)], 0)


def prepare_clip(pose, left, right, feature_fn=None):
    """Model input as the LIVE app builds it: features, then clips longer than T frames are
    time-compressed (a slow signer's sign is not cut), shorter ones edge-padded. (T, FEAT_DIM).
    feature_fn: another per-frame feature function, e.g. stgcn_hands.graph_features -> (T, 65, 6)."""
    x = (feature_fn or clip_features)(np.asarray(pose), np.asarray(left), np.asarray(right))
    if len(x) > T:
        src = np.linspace(0, len(x) - 1, T)
        lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, len(x) - 1)
        w = (src - lo).reshape(-1, *([1] * (x.ndim - 1)))
        x = x[lo] * (1 - w) + x[hi] * w
    return fix_length(x).astype(np.float32)


def clip_features(pose, left, right):
    """(F,33,4),(F,21,3),(F,21,3) -> (F, FEAT_DIM). Length is NOT fixed here."""
    body, _ = _interp_nan(pose[:, :N_BODY, :2])
    mid = (body[:, 11] + body[:, 12]) / 2                       # shoulder centre
    width = np.linalg.norm(body[:, 11] - body[:, 12], axis=1).mean() + 1e-6
    centre = mid.mean(0)
    parts = [((body - centre) / width).reshape(len(body), -1)]
    for hand in (left, right):
        h, pres = _interp_nan(hand, max_gap=3)
        size = np.linalg.norm(h[:, 9, :2] - h[:, 0, :2], axis=1)[:, None, None] + 1e-6
        shape = ((h - h[:, :1]) / size) * pres[:, None, None]   # handshape: wrist-relative, scale-free
        loc = ((h[:, 0, :2] - centre) / width) * pres[:, None]  # where the hand is vs the shoulders
        parts += [shape.reshape(len(h), -1), loc, pres[:, None].astype(np.float32)]
    return np.concatenate(parts, 1).astype(np.float32)
