#!/usr/bin/env python3
"""Live sign recognition from a webcam (or a video file for testing), with the
accept / verify / unknown policy (policy.py) and user feedback for continual learning.

    python live_app.py                 # default webcam
    python live_app.py --camera 1      # another webcam
    python live_app.py --video clip.mp4

How to use: stand/sit facing the camera with upper body visible, hands down.
Raise your hands and sign, then lower your hands (the "pause"). Then, depending on the policy:
  accept   confident and looks like a known sign -> the word is added to the sentence
  verify   not sure (or, with a v2 policy, the second model names another sign) -> choose the right word
  unknown  looks like a sign the model does not know -> choose a word, or teach it as a new sign
The words offered are the 5 most probable signs (policy v1) or the conformal candidate set (policy
v2: 2-5 words that contain the right sign for ~98 % of signs).
Keys while choosing:
  1-5  that word        6  none of these: type the new sign's name (Enter saves, Esc goes back)
  0    skip (nothing saved)
  No answer within --verify-timeout seconds -> skipped ("unresolved"); nothing is added.
Other keys:  SPACE manual mode: start/stop a recording   M toggle auto/manual
             BACKSPACE remove the last word   C clear the sentence   Q/ESC quit

Every sign is logged under feedback/<session>/ (landmarks only, no images): events.jsonl plus
clip_XXXX.npz in the dataset's format. Only user-given labels (a chosen word or a new sign) are
marked replay_eligible for retraining; auto-accepted, skipped and unanswered signs are not.
"""
import argparse
import json
import os
import threading
import time

import cv2
import numpy as np

from features import FPS
from pipeline import DEFAULT_MODEL, HERE, SIZE, LandmarkDetector, Segmenter, SignClassifier, hands_active, letterbox

HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, LIGHT, GREY, DIM, ORANGE, GREEN, RED = ((255, 255, 255), (200, 200, 200), (150, 150, 150),
                                               (120, 120, 120), (0, 170, 255), (0, 200, 0), (0, 0, 255))
REPLAY_ELIGIBLE = ("confirm_top1", "correct_topk", "new_sign")
ACTION_TEXT = {"auto_accept": "auto-accepted", "confirm_top1": "confirmed by you", "correct_topk": "corrected by you",
               "new_sign": "new sign saved", "reject": "skipped", "unresolved": "no answer - skipped"}


class LatestFrame:
    """Reads the camera in a background thread and keeps only the newest frame (no lag build-up)."""

    def __init__(self, cap):
        self.cap, self.frame, self.ok = cap, None, True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if not ok:
                self.ok = False
                break
            self.frame = f

    def read(self):
        return self.frame


class FeedbackLog:
    """events.jsonl + one landmark file per sign (same arrays as the dataset .npz files)."""

    def __init__(self, root, model_path, policy):
        self.dir = os.path.join(root, time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self.file = open(os.path.join(self.dir, "events.jsonl"), "a", encoding="utf-8")
        self.n = 0
        self.meta = {"model": os.path.abspath(model_path), "policy_calibrated": policy.calibrated}

    def write(self, action, decision, clip, label, response_seconds):
        self.n += 1
        name = f"clip_{self.n:04d}.npz"
        pose, left, right = (np.stack(a) for a in zip(*clip))
        np.savez_compressed(os.path.join(self.dir, name), pose=pose, left_hand=left, right_hand=right)
        rec = {"id": self.n, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "action": action, "label": label,
               "new_sign": action == "new_sign", "replay_eligible": action in REPLAY_ELIGIBLE,
               "route": decision["route"], "reason": decision.get("reason"), "predicted": decision["top"][0][0],
               "top5": [[s, round(p, 4)] for s, p in decision.get("top5", decision["top"])],
               "chips": [[s, round(p, 4)] for s, p in decision["top"]],
               "conformal_set_size": decision.get("conformal_set_size"), "veto": decision.get("veto"),
               "confidence": round(decision["confidence"], 4), "unknown_score": decision.get("unknown_score"),
               "policy_version": decision.get("policy_version"),
               "response_seconds": round(response_seconds, 2), "clip": name, **self.meta}
        self.file.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.file.flush()


class Session:
    """The sentence being built, the sign waiting for the user's answer, and the feedback log.
    Pure logic (no drawing, no camera), so it can be tested on its own."""

    def __init__(self, timeout, log=None):
        self.words, self.pending, self.typing, self.last = [], None, None, None
        self.timeout, self.log = timeout, log

    @property
    def waiting(self):
        return self.pending is not None

    def on_sign(self, decision, clip, now):
        if decision["route"] == "accept":
            self._finish("auto_accept", decision, clip, decision["top"][0][0], now, now)
        else:
            self.pending = {"decision": decision, "clip": clip, "t0": now}

    def preview(self, decision):
        """Video-file mode: show the decision without asking or logging."""
        self.last = {"action": decision["route"], "label": decision["top"][0][0], "decision": decision}

    def _finish(self, action, decision, clip, label, t0, now):
        if label:
            self.words.append(label)
        self.last = {"action": action, "label": label, "decision": decision}
        if self.log:
            self.log.write(action, decision, clip, label, now - t0)
        self.pending, self.typing = None, None

    def _resolve(self, action, label, now):
        p = self.pending
        self._finish(action, p["decision"], p["clip"], label, p["t0"], now)

    def on_key(self, key, now):
        """Handles a key while a sign waits for an answer. Returns True if the key was used."""
        if not self.waiting:
            return False
        top = self.pending["decision"]["top"]
        if self.typing is not None:                     # typing the name of a new sign
            if key in (13, 10):
                if self.typing.strip():
                    self._resolve("new_sign", self.typing.strip(), now)
            elif key == 27:
                self.typing = None                      # back to the word choices
            elif key in (8, 127):
                self.typing = self.typing[:-1]
            elif 32 <= key < 127:
                self.typing += chr(key)
            return True
        if ord("1") <= key <= ord("5") and key - ord("1") < len(top):
            i = key - ord("1")
            self._resolve("confirm_top1" if i == 0 else "correct_topk", top[i][0], now)
            return True
        if key == ord("6"):
            self.typing = ""
            return True
        if key == ord("0"):
            self._resolve("reject", None, now)
            return True
        return False

    def tick(self, now):
        """No answer in time -> unresolved (nothing added). No timeout while the user is typing."""
        if self.waiting and self.typing is None and now - self.pending["t0"] > self.timeout:
            self._resolve("unresolved", None, now)

    def remaining(self, now):
        return max(0.0, self.timeout - (now - self.pending["t0"])) if self.waiting else 0.0


def _wrap(words, width=24):
    lines, cur = [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur); cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    return lines + ([cur] if cur else [])


def draw(view, lm, state, session, fps, manual, now):
    pose, left, right = lm
    s = SIZE
    for hand, col in ((left, (80, 200, 255)), (right, (255, 160, 80))):
        if np.isnan(hand[0, 0]):
            continue
        pts = (hand[:, :2] * s).astype(int)
        for a, b in HAND_LINKS:
            cv2.line(view, tuple(pts[a]), tuple(pts[b]), col, 2)
    for i in (11, 12, 13, 14, 15, 16):
        if not np.isnan(pose[i, 0]):
            cv2.circle(view, (int(pose[i, 0] * s), int(pose[i, 1] * s)), 4, (200, 200, 200), -1)
    view = cv2.flip(view, 1)  # mirror for display only (the model saw the unmirrored frame)
    panel = np.full((SIZE, 300, 3), 30, np.uint8)

    def put(text, y, scale=0.55, col=LIGHT, th=1):
        cv2.putText(panel, text, (15, y), FONT, scale, col, th)

    put(state, 40, 0.9, RED if state == "RECORDING" else (ORANGE if state == "CHOOSE" else GREEN), 2)
    put(f"{'MANUAL (SPACE)' if manual else 'AUTO'}  {fps:4.1f} fps", 70, 0.5, (180, 180, 180))
    if fps and fps < 7:
        put("slow: accuracy may drop", 92, 0.5, (0, 140, 255))
    if session.waiting:
        d = session.pending["decision"]
        put("Unknown sign?" if d["route"] == "unknown" else "Not sure - which sign?", 122, 0.6, ORANGE, 2)
        if d.get("veto") and not d["veto"]["agree"] and d["route"] == "verify":
            put("(the two models disagree)", 140, 0.42, GREY)
        if session.typing is not None:
            put("New sign - type its name:", 160)
            put(session.typing + "_", 195, 0.75, WHITE, 2)
            put("Enter = save   Esc = back", 230, 0.45, GREY)
        else:
            for i, (sign, p) in enumerate(d["top"]):
                put(f"{i + 1}  {sign}  {p:.0%}", 152 + 26 * i, 0.55, WHITE if i == 0 else LIGHT)
            y = 152 + 26 * len(d["top"])
            put("6  none of these: new sign", y, 0.55, ORANGE)
            put("0  skip", y + 26, 0.5, GREY)
            put(f"auto-skip in {session.remaining(now):.0f} s", y + 50, 0.45, GREY)
    elif session.last:
        last, d = session.last, session.last["decision"]
        put(last["label"] or "(skipped)", 160, 1.0, WHITE if last["label"] else GREY, 2)
        extra = f"  {d['confidence']:.0%}" if last["action"] in ("auto_accept", "accept", "verify", "unknown") else ""
        put(ACTION_TEXT.get(last["action"], last["action"]) + extra, 190, 0.5, GREY)
        if last["action"] in ("verify", "unknown"):       # video-file mode: show the alternatives
            for i, (sign, p) in enumerate(d["top"][1:4]):
                put(f"{sign}  {p:.0%}", 222 + 24 * i, 0.5, GREY)
    put("Sentence:", 378, 0.5, GREY)
    for i, line in enumerate(_wrap(session.words)[-3:]):
        put(line, 404 + 25 * i, 0.6, WHITE)
    put("Q quit  M mode  C clear  BKSP undo", SIZE - 15, 0.42, DIM)
    return np.hstack([view, panel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="use a video file instead of the camera (no questions, no logging)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="path to model.pt")
    ap.add_argument("--policy", help="policy.json (default: the one next to the model, if it exists)")
    ap.add_argument("--manual", action="store_true", help="start in manual (SPACE) mode")
    ap.add_argument("--verify-timeout", type=float, default=20.0, help="seconds to answer before a sign is skipped")
    ap.add_argument("--log-dir", default=os.path.join(HERE, "feedback"), help="where feedback sessions are saved")
    ap.add_argument("--no-log", action="store_true", help="do not save feedback")
    a = ap.parse_args()

    detector = LandmarkDetector()
    classifier = SignClassifier(a.model, a.policy)
    seg = Segmenter(manual=a.manual)
    cap = cv2.VideoCapture(a.video if a.video else a.camera)
    if not cap.isOpened():
        raise SystemExit(f"could not open {'video ' + a.video if a.video else 'camera %d' % a.camera}")
    cam = None if a.video else LatestFrame(cap)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    log = None if (a.no_log or a.video) else FeedbackLog(a.log_dir, a.model, classifier.policy)
    session = Session(a.verify_timeout, log)
    print(f"{len(classifier.classes)} signs loaded ({'calibrated policy' if classifier.policy.calibrated else 'no policy file: fallback rule'}). "
          f"Raise your hands to sign, lower them to finish. Q quits." + (f" Feedback -> {log.dir}" if log else ""))

    def report(d):
        print(f"-> [{d['route']}] " + ", ".join(f"{s} {p:.0%}" for s, p in d["top"]), flush=True)

    last_t, fps, n_video = 0.0, 0.0, 0
    while True:
        if cam:  # camera: sample the newest frame every 1/FPS s
            wait = last_t + 1 / FPS - time.time()
            if wait > 0:
                time.sleep(wait)
            frame = cam.read()
            if frame is None:
                if not cam.ok:
                    break
                continue
            now = time.time()
            fps = 0.8 * fps + 0.2 / max(now - last_t, 1e-3) if last_t else FPS
            last_t = now
        else:    # video file: take frames at 10 fps of video time
            ok, frame = cap.read()
            if not ok:
                clip = seg.flush()
                if clip is not None:
                    report(classifier.decide(*zip(*clip)))
                break
            idx, n_video = n_video, n_video + 1
            if idx and int(idx * FPS / video_fps) == int((idx - 1) * FPS / video_fps):
                continue  # drop frames to get 10 fps from higher-fps videos
            fps = FPS
        now = time.time()
        img = letterbox(frame)
        lm = detector(img)
        key = cv2.waitKey(1) & 0xFF
        was_waiting = session.waiting
        if key != 255 and session.on_key(key, now):
            pass                                        # the key answered the pending sign
        elif key in (ord("q"), 27):
            break
        elif key == ord("m"):
            seg = Segmenter(manual=not seg.manual)
        elif key == 8 and not session.waiting and session.words:
            session.words.pop()
        elif key == ord("c") and not session.waiting:
            session.words.clear()
        session.tick(now)
        if was_waiting and not session.waiting:
            seg = Segmenter(manual=seg.manual)          # start fresh after the answer
        if not session.waiting:                          # recognition pauses while the user chooses
            clip = seg.push(lm, toggle=(key == ord(" ")))
            if clip is not None:
                d = classifier.decide(*zip(*clip))
                report(d)
                if a.video:
                    session.preview(d)
                else:
                    session.on_sign(d, clip, now)
        state = ("CHOOSE" if session.waiting else "RECORDING" if seg.recording
                 else ("ready" if not hands_active(*lm) else "hands up"))
        cv2.imshow("SSL sign recognition", draw(img.copy(), lm, state, session, fps, seg.manual, now))
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
