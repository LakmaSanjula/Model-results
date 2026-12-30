#!/usr/bin/env python3
"""Extract MediaPipe pose + hand landmarks from the SSL-400 videos.

Works the same on a local machine and on Google Colab.

Output: one .npz per video, mirroring the input folder layout:
    <out>/<Category>/<Sign>/<Sign>_001.npz
        pose        (T, 33, 4)  x, y, z, visibility    (NaN if no person found)
        left_hand   (T, 21, 3)  x, y, z                (NaN if not found)
        right_hand  (T, 21, 3)  x, y, z                (NaN if not found)
        fps         scalar
Plus <out>/manifest.csv with per-video stats (frames, hand coverage, errors).

"left"/"right" are MediaPipe's handedness labels on the UNMIRRORED frame.
The live system must feed frames the same way (do not mirror before inference).

The script is resumable: videos whose .npz already exists are skipped.

Usage:
    pip install mediapipe opencv-python-headless numpy
    python extract_landmarks.py --videos "Dataset - Original" --out "Dataset - Landmarks"
    python extract_landmarks.py ... --limit 40        # quick benchmark
"""
import argparse
import csv
import os
import sys
import time
import urllib.request
from multiprocessing import Pool

import numpy as np

MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}

_hand = _pose = None


def ensure_models(model_dir):
    os.makedirs(model_dir, exist_ok=True)
    for name, url in MODEL_URLS.items():
        path = os.path.join(model_dir, name)
        if not os.path.exists(path):
            print(f"downloading {name} ...", flush=True)
            urllib.request.urlretrieve(url, path)


def _init_worker(model_dir, use_gpu):
    global _hand, _pose
    import cv2
    cv2.setNumThreads(1)
    from mediapipe.tasks.python import BaseOptions, vision

    def opts(name):
        if use_gpu:
            return BaseOptions(model_asset_path=os.path.join(model_dir, name),
                               delegate=BaseOptions.Delegate.GPU)
        return BaseOptions(model_asset_path=os.path.join(model_dir, name))

    def make(use):
        h = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=opts("hand_landmarker.task") if use else
            BaseOptions(model_asset_path=os.path.join(model_dir, "hand_landmarker.task")),
            num_hands=2, min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
        p = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=opts("pose_landmarker_full.task") if use else
            BaseOptions(model_asset_path=os.path.join(model_dir, "pose_landmarker_full.task"))))
        return h, p

    try:
        _hand, _pose = make(use_gpu)
    except Exception as e:  # GPU delegate is unavailable in many pip builds
        if use_gpu:
            print(f"[worker {os.getpid()}] GPU delegate failed ({e}); using CPU", flush=True)
            _hand, _pose = make(False)
        else:
            raise


def process(job):
    src, dst = job
    import cv2
    import mediapipe as mp
    t0 = time.time()
    try:
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        pose, lh, rh = [], [], []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=np.ascontiguousarray(frame[:, :, ::-1]))
            pr = _pose.detect(img)
            p = np.full((33, 4), np.nan, np.float32)
            if pr.pose_landmarks:
                p[:] = [[l.x, l.y, l.z, l.visibility] for l in pr.pose_landmarks[0]]
            hr = _hand.detect(img)
            l = np.full((21, 3), np.nan, np.float32)
            r = np.full((21, 3), np.nan, np.float32)
            best = {}
            for lms, hd in zip(hr.hand_landmarks, hr.handedness):
                side, score = hd[0].category_name, hd[0].score
                if side not in best or score > best[side][0]:
                    best[side] = (score, lms)
            if "Left" in best:
                l[:] = [[q.x, q.y, q.z] for q in best["Left"][1]]
            if "Right" in best:
                r[:] = [[q.x, q.y, q.z] for q in best["Right"][1]]
            pose.append(p); lh.append(l); rh.append(r)
        cap.release()
        n = len(pose)
        if n == 0:
            return src, 0, 0.0, 0.0, 0.0, time.time() - t0, "no frames decoded"
        pose, lh, rh = np.stack(pose), np.stack(lh), np.stack(rh)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, pose=pose, left_hand=lh, right_hand=rh, fps=np.float32(fps))
        os.replace(tmp, dst)  # atomic: interrupted runs never leave half-written files
        pose_cov = float((~np.isnan(pose[:, 0, 0])).mean())
        hand_cov = float(((~np.isnan(lh[:, 0, 0])) | (~np.isnan(rh[:, 0, 0]))).mean())
        both_cov = float(((~np.isnan(lh[:, 0, 0])) & (~np.isnan(rh[:, 0, 0]))).mean())
        return src, n, pose_cov, hand_cov, both_cov, time.time() - t0, ""
    except Exception as e:
        return src, 0, 0.0, 0.0, 0.0, time.time() - t0, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="root folder of the original videos")
    ap.add_argument("--out", required=True, help="output folder for .npz files")
    ap.add_argument("--models", default="mp_models", help="where to keep/download model files")
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes")
    ap.add_argument("--gpu", action="store_true", help="try the GPU delegate (falls back to CPU)")
    ap.add_argument("--limit", type=int, default=0, help="only process N videos (benchmark)")
    a = ap.parse_args()

    ensure_models(a.models)
    jobs = []
    for dp, _, fns in os.walk(a.videos):
        for f in sorted(fns):
            if os.path.splitext(f)[1].lower() not in VIDEO_EXT:
                continue
            src = os.path.join(dp, f)
            rel = os.path.splitext(os.path.relpath(src, a.videos))[0] + ".npz"
            dst = os.path.join(a.out, rel)
            if not os.path.exists(dst):
                jobs.append((src, dst))
    jobs.sort()
    if a.limit:
        jobs = jobs[:: max(1, len(jobs) // a.limit)][: a.limit]  # spread across classes
    print(f"{len(jobs)} videos to process with {a.workers} workers", flush=True)
    if not jobs:
        return

    os.makedirs(a.out, exist_ok=True)
    man_path = os.path.join(a.out, "manifest.csv")
    new = not os.path.exists(man_path)
    t0 = time.time(); frames = 0; errors = 0
    with open(man_path, "a", newline="") as mf, \
            Pool(a.workers, initializer=_init_worker, initargs=(a.models, a.gpu)) as pool:
        w = csv.writer(mf)
        if new:
            w.writerow(["video", "frames", "pose_coverage", "hand_coverage", "both_hands_coverage", "seconds", "error"])
        for i, res in enumerate(pool.imap_unordered(process, jobs, chunksize=2), 1):
            src, n, pc, hc, bc, sec, err = res
            w.writerow([os.path.relpath(src, a.videos), n, f"{pc:.3f}", f"{hc:.3f}", f"{bc:.3f}", f"{sec:.1f}", err])
            frames += n; errors += bool(err)
            if i % 25 == 0 or i == len(jobs):
                mf.flush()
                el = time.time() - t0
                eta = el / i * (len(jobs) - i)
                print(f"{i}/{len(jobs)}  {frames / el:.1f} frames/s  errors={errors}  "
                      f"elapsed {el / 60:.1f} min  ETA {eta / 60:.1f} min", flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
