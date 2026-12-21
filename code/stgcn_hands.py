"""ST-GCN for the 83-sign BiGRU dataset (pose + both hands).

Same architecture as the earlier pose-only research model
(report-mc/ssl400-research/src/models/stgcn.py): spatial-partition graph convolution with
learnable edge importance, 4 blocks 64-64-128-256, temporal kernel 9, joint+velocity+bone
streams built inside the model, block dropout 0.1, head dropout 0.5.

What changes is the graph, so that the ST-GCN sees the same landmarks as the BiGRU:
    nodes  0..22   upper-body pose (MediaPipe Pose 0..22, legs ignored, as in features.py)
    nodes 23..43   'left_hand'  (MediaPipe handedness label; sits on pose wrist 15)
    nodes 44..64   'right_hand' (sits on pose wrist 16)
Hand wrists are joined to the matching pose wrist; the face is joined to the shoulders
(the original pose graph left the face disconnected from the body).

Per-node channels (C = 6), computed from the raw landmarks with the same normalisation,
gap filling and hand-present rules as features.clip_features:
    0-1  position relative to the shoulder centre / shoulder width       (all nodes)
    2-4  hand shape: wrist-relative, divided by hand size                (hand nodes; 0 for body)
    5    present flag                                                    (1 for body)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from features import N_BODY, _interp_nan

N_HAND = 21
NUM_NODES = N_BODY + 2 * N_HAND          # 65
IN_CHANNELS = 6
L0, R0 = N_BODY, N_BODY + N_HAND         # first node of each hand
ROOT = 0                                 # nose: on the midline, joined to both shoulders

POSE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (0, 9), (0, 10),
    (0, 11), (0, 12),                                   # face -> shoulders (neck)
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]
HAND_PARENT = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
BODY_PARENT = [0, 0, 1, 2, 0, 4, 5, 3, 6, 0, 0, 0, 0, 11, 12, 13, 14, 15, 16, 15, 16, 15, 16]

EDGES = (POSE_EDGES
         + [(a + L0, b + L0) for a, b in HAND_EDGES]
         + [(a + R0, b + R0) for a, b in HAND_EDGES]
         + [(15, L0), (16, R0)])
BONE_PARENTS = (BODY_PARENT
                + [15] + [p + L0 for p in HAND_PARENT[1:]]
                + [16] + [p + R0 for p in HAND_PARENT[1:]])
assert len(BONE_PARENTS) == NUM_NODES


# ------------------------------------------------------------------ input
def graph_features(pose, left, right):
    """(F,33,4),(F,21,3),(F,21,3) -> (F, 65, 6). Length is NOT fixed here (see features.fix_length)."""
    body, _ = _interp_nan(pose[:, :N_BODY, :2])
    mid = (body[:, 11] + body[:, 12]) / 2
    width = np.linalg.norm(body[:, 11] - body[:, 12], axis=1).mean() + 1e-6
    centre = mid.mean(0)
    F = len(body)
    out = np.zeros((F, NUM_NODES, IN_CHANNELS), np.float32)
    out[:, :N_BODY, 0:2] = (body - centre) / width
    out[:, :N_BODY, 5] = 1.0
    for hand, s in ((left, L0), (right, R0)):
        h, pres = _interp_nan(hand, max_gap=3)
        p = pres[:, None].astype(np.float32)
        size = np.linalg.norm(h[:, 9, :2] - h[:, 0, :2], axis=1)[:, None, None] + 1e-6
        out[:, s:s + N_HAND, 0:2] = ((h[..., :2] - centre) / width) * p[..., None]
        out[:, s:s + N_HAND, 2:5] = ((h - h[:, :1]) / size) * p[..., None]
        out[:, s:s + N_HAND, 5] = p
    return out


# ------------------------------------------------------------------ graph
def _root_distance(n, edges, root):
    """Breadth-first hop distance of every node to the root."""
    nbr = [[] for _ in range(n)]
    for i, j in edges:
        nbr[i].append(j); nbr[j].append(i)
    dist = np.full(n, -1); dist[root] = 0; queue = [root]
    while queue:
        i = queue.pop(0)
        for j in nbr[i]:
            if dist[j] < 0:
                dist[j] = dist[i] + 1; queue.append(j)
    assert (dist >= 0).all(), "graph is not connected"
    return dist


def _normalize(A):
    deg = A.sum(0)
    deg[deg == 0] = 1
    return A @ np.diag(1.0 / deg)


def spatial_adjacency():
    """Self / centripetal / centrifugal partitions (Yan et al., 2018)."""
    n = NUM_NODES
    root = _root_distance(n, EDGES, ROOT)
    A = np.zeros((3, n, n), np.float32)
    A[0] = np.eye(n)
    for i, j in EDGES:
        for a, b in ((i, j), (j, i)):         # message from node a to node b
            A[1 if root[a] > root[b] else 2, a, b] = 1
    return np.stack([_normalize(a) for a in A]).astype(np.float32)


# ------------------------------------------------------------------ model
class SpatialGraphConv(nn.Module):
    def __init__(self, cin, cout, A):
        super().__init__()
        self.register_buffer("A", torch.tensor(A))
        self.k = A.shape[0]
        self.conv = nn.Conv2d(cin, cout * self.k, 1)
        self.edge_importance = nn.Parameter(torch.ones_like(self.A))

    def forward(self, x):
        n, _, t, v = x.shape
        x = self.conv(x).view(n, self.k, -1, t, v)
        return torch.einsum("nkctv,kvw->nctw", x, self.A * self.edge_importance)


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, A, stride=1, residual=True, kernel=9, dropout=0.0):
        super().__init__()
        pad = (kernel - 1) // 2
        self.gcn = SpatialGraphConv(cin, cout, A)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, (kernel, 1), (stride, 1), (pad, 0)),
            nn.BatchNorm2d(cout),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity())
        if not residual:
            self.res = None
        elif cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU(inplace=True)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        y = self.tcn(self.gcn(x))
        return self.relu(y if self.res is None else y + self.res(x))


class STGCNHands(nn.Module):
    """Input: (B, T, V=65, C=6), the layout returned by graph_features after fix_length."""

    def __init__(self, n_classes, channels=(64, 64, 128, 256), kernel=9, dropout=0.5,
                 block_dropout=0.1, streams=("joint", "velocity", "bone")):
        super().__init__()
        A = spatial_adjacency()
        self.streams = tuple(streams)
        cin = IN_CHANNELS * len(self.streams)
        self.register_buffer("parents", torch.tensor(BONE_PARENTS))
        self.data_bn = nn.BatchNorm1d(cin * NUM_NODES)
        blocks, nb = [], len(channels)
        for i, cout in enumerate(channels):
            stride = 2 if (i >= nb - 2 and i >= 2) else 1
            blocks.append(STGCNBlock(cin, cout, A, stride, residual=i != 0, kernel=kernel,
                                     dropout=block_dropout if i != 0 else 0.0))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(channels[-1], n_classes)
        nn.init.normal_(self.fc.weight, 0, 0.01)
        nn.init.zeros_(self.fc.bias)

    def _streams(self, x):                      # x: (N, C, T, V)
        out = []
        for s in self.streams:
            if s == "joint":
                out.append(x)
            elif s == "velocity":
                v = torch.zeros_like(x)
                v[:, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
                out.append(v)
            elif s == "bone":
                out.append(x - x[..., self.parents])
        return torch.cat(out, 1)

    def forward(self, x):
        x = self._streams(x.permute(0, 3, 1, 2).contiguous())   # (N, C, T, V)
        n, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 1, 3, 2).reshape(n, c * v, t))
        x = x.view(n, c, v, t).permute(0, 1, 3, 2).contiguous()
        for b in self.blocks:
            x = b(x)
        return self.fc(self.drop(x.mean((2, 3))))
