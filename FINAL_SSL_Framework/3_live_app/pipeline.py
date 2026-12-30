"""Live recognition pipeline: frame -> landmarks -> sign segment -> prediction.

Everything here deliberately matches how the training data was produced:
  * frames letterboxed to 512x512 and sampled at 10 fps (like the dataset videos)
  * frames are NOT mirrored before MediaPipe (mirror only for display)
  * same MediaPipe models / thresholds / hand-selection rule as extract_landmarks.py
  * same feature code (features.py) as train.py
"""
import collections
import os

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision

from features import FPS, prepare_clip
from policy import Policy
from train import SignGRU

SIZE = 512
HERE = os.path.dirname(os.path.abspath(__file__))


def letterbox(frame, size=SIZE):
    """Fit the frame into a black size x size square, keeping aspect ratio (as the dataset videos)."""
    h, w = frame.shape[:2]
    s = size / max(h, w)
    nw, nh = round(w * s), round(h * s)
    out = np.zeros((size, size, 3), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


class LandmarkDetector:
    """Same settings as extract_landmarks.py (IMAGE mode, 2 hands, 0.3 thresholds)."""

    def __init__(self, model_dir=os.path.join(HERE, "mp_models")):
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "hand_landmarker.task")),
            num_hands=2, min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(model_dir, "pose_landmarker_full.task"))))

    def __call__(self, frame_bgr):
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_bgr[:, :, ::-1]))
        p = np.full((33, 4), np.nan, np.float32)
        pr = self.pose.detect(img)
        if pr.pose_landmarks:
            p[:] = [[l.x, l.y, l.z, l.visibility] for l in pr.pose_landmarks[0]]
        left = np.full((21, 3), np.nan, np.float32)
        right = np.full((21, 3), np.nan, np.float32)
        hr = self.hand.detect(img)
        best = {}
        for lms, hd in zip(hr.hand_landmarks, hr.handedness):
            side, score = hd[0].category_name, hd[0].score
            if side not in best or score > best[side][0]:
                best[side] = (score, lms)
        if "Left" in best:
            left[:] = [[q.x, q.y, q.z] for q in best["Left"][1]]
        if "Right" in best:
            right[:] = [[q.x, q.y, q.z] for q in best["Right"][1]]
        return p, left, right


DEFAULT_MODEL = os.path.join(HERE, "runs", "final_83signs_v2_energy", "model.pt")


def _sha1(path):
    import hashlib
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


class SignClassifier:
    def __init__(self, model_path=DEFAULT_MODEL, policy_path=None, use_policy=True):
        """use_policy=False skips loading policy.json (decide() then uses the fallback rule).
        A policy v2 with a "veto" entry also loads the second model (ST-GCN) named there."""
        ck = torch.load(model_path, map_location="cpu")
        self.classes = ck["classes"]
        self.model = SignGRU(len(self.classes), ck.get("feat_dim", 178), head=ck.get("head", "linear"))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.policy = (Policy.for_model(model_path, self.classes, policy_path) if use_policy
                       else Policy.fallback(self.classes))
        self.veto_model = None
        if self.policy.veto:
            self.veto_model = self._load_veto(model_path, policy_path)

    def _load_veto(self, model_path, policy_path):
        from stgcn_hands import STGCNHands
        v = self.policy.veto
        base = os.path.dirname(os.path.abspath(policy_path or model_path))
        path = os.path.join(base, v["model_file"])
        if not os.path.exists(path):
            raise SystemExit(f"the policy needs the veto model {path} (copy it next to policy.json)")
        if v.get("model_sha1") and _sha1(path) != v["model_sha1"]:
            raise SystemExit(f"{path} is not the veto model the policy was calibrated with")
        ck = torch.load(path, map_location="cpu")
        if ck["classes"] != self.classes:
            raise SystemExit(f"{path} has a different sign list than the main model")
        m = STGCNHands(len(self.classes), streams=tuple(ck["streams"])) if ck.get("streams") else STGCNHands(len(self.classes))
        m.load_state_dict(ck["state_dict"])
        return m.eval()

    @torch.no_grad()
    def veto_top1(self, pose, left, right):
        """Index of the second model's (ST-GCN) top sign, or None without a veto model."""
        if self.veto_model is None:
            return None
        from stgcn_hands import graph_features
        x = torch.tensor(prepare_clip(np.stack(pose), np.stack(left), np.stack(right), graph_features)[None])
        return int(self.veto_model(x)[0].argmax())

    @torch.no_grad()
    def outputs(self, pose, left, right):
        """-> (logits (C,), embedding (D,)) for one clip. Slow signers' clips are time-compressed
        rather than cut (features.prepare_clip)."""
        x = torch.tensor(prepare_clip(np.stack(pose), np.stack(left), np.stack(right))[None])
        emb = self.model.embed(x)
        return self.model.head(emb)[0], emb[0].numpy()

    def __call__(self, pose, left, right, k=3):
        """Top-k (sign, raw softmax probability). Unchanged output; used by selftest.py."""
        logits, _ = self.outputs(pose, left, right)
        probs = torch.softmax(logits[None], 1)[0].numpy()
        top = np.argsort(-probs)[:k]
        return [(self.classes[i], float(probs[i])) for i in top]

    def decide(self, pose, left, right, k=5):
        """Accept / verify / unknown decision with the candidate chips (see policy.py)."""
        logits, emb = self.outputs(pose, left, right)
        return self.policy.decide(logits.numpy(), emb, k, self.veto_top1(pose, left, right))


def hands_active(pose, left, right):
    """True when a hand is raised into the signing space (above a 'rest line' below the shoulders).
    Works for standing and seated users (does not need the hips to be visible)."""
    if np.isnan(pose[11, 0]) or np.isnan(pose[12, 0]):
        return False
    sh_y = (pose[11, 1] + pose[12, 1]) / 2
    width = abs(pose[11, 0] - pose[12, 0])
    rest_line = sh_y + 0.9 * width
    for h in (left, right):
        if not np.isnan(h[0, 0]) and h[0, 1] < rest_line:
            return True
    for wi in (15, 16):  # pose wrists as a backup when the hand model misses
        if pose[wi, 3] > 0.5 and pose[wi, 1] < rest_line:
            return True
    return False


class Segmenter:
    """Cuts the frame stream into single-sign clips.

    IDLE      -> keep a short pre-roll; a hand raised for START frames starts recording
    RECORDING -> collect frames; hands down for END frames ("the pause") ends the sign
    A finished clip is returned from push() once; otherwise push() returns None.
    Dataset clips are ~3.2 s with rest pose at both ends; pre/post-roll reproduces that.
    """
    PRE, START, END, MAX, MIN_ACTIVE = 6, 2, 4, 6 * FPS, 4

    def __init__(self, manual=False):
        self.manual = manual  # manual: SPACE starts/stops a recording; auto: hand raise / hands down
        self.pre = collections.deque(maxlen=self.PRE)
        self.reset()

    def reset(self):
        self.recording = False
        self.frames, self.active_run, self.idle_run, self.n_active = [], 0, 0, 0

    def push(self, lm, toggle=False):
        """lm = (pose, left, right); toggle = SPACE pressed (manual mode only)."""
        active = hands_active(*lm)
        if not self.recording:
            self.pre.append(lm)
            self.active_run = self.active_run + 1 if active else 0
            if (toggle if self.manual else self.active_run >= self.START):
                self.recording = True
                self.frames = list(self.pre)          # includes the current frame
                self.n_active = self.MIN_ACTIVE if self.manual else self.active_run
            return None
        self.frames.append(lm)
        self.n_active += active
        self.idle_run = 0 if active else self.idle_run + 1
        end = toggle if self.manual else self.idle_run >= self.END
        if not (end or len(self.frames) >= self.MAX):
            return None
        return self.flush()

    def flush(self):
        """End the current recording now (e.g. end of a video). Returns the clip or None."""
        if not self.recording:
            return None
        clip, ok = self.frames, self.n_active >= self.MIN_ACTIVE
        self.reset(); self.pre.clear()
        return clip if ok else None
