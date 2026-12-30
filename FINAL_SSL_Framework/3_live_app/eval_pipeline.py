#!/usr/bin/env python3
"""Headless end-to-end test of the live pipeline on dataset videos.

Streams each video frame-by-frame through exactly the live path
(letterbox -> LandmarkDetector -> Segmenter (auto) -> SignClassifier) and reports:
  * segmentation: did the auto segmenter find exactly one sign?
  * accuracy of the live path, and of the same model on the whole clip (no segmentation)

NOTE: the final model was trained on all dataset videos, so accuracy here is inflated;
the point is to check that segmentation and the live path work, not to measure accuracy.

    python eval_pipeline.py --n 150
"""
import argparse
import collections
import json
import os
import random

import cv2

from pipeline import LandmarkDetector, Segmenter, SignClassifier, letterbox


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="Dataset - Original")
    ap.add_argument("--vocab", default="vocabulary.json")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    vocab = json.load(open(a.vocab)); merge = vocab.get("merge", {}); signs = set(vocab["signs"])
    vids = []
    for dp, _, fns in os.walk(a.videos):
        folder = os.path.basename(dp); label = merge.get(folder, folder)
        if label in signs:
            vids += [(label, os.path.join(dp, f)) for f in sorted(fns)]
    random.seed(a.seed); vids = random.sample(vids, min(a.n, len(vids)))

    det, clf = LandmarkDetector(), SignClassifier()
    seg_count = collections.Counter(); live_ok = full_ok = live_n = 0; lengths = []
    for i, (label, path) in enumerate(vids, 1):
        cap = cv2.VideoCapture(path); seg = Segmenter(); clips = []; allf = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            lm = det(letterbox(f)); allf.append(lm)
            c = seg.push(lm)
            if c is not None:
                clips.append(c)
        c = seg.flush()
        if c is not None:
            clips.append(c)
        seg_count[min(len(clips), 2)] += 1
        full_ok += clf(*zip(*allf))[0][0] == label
        if clips:
            best = max(clips, key=len); lengths.append(len(best)); live_n += 1
            live_ok += clf(*zip(*best))[0][0] == label
        if i % 25 == 0:
            print(f"{i}/{len(vids)}", flush=True)
    n = len(vids)
    print(f"\nvideos: {n}")
    print(f"segments found: none {seg_count[0]} ({seg_count[0]/n:.0%}) | exactly one {seg_count[1]} ({seg_count[1]/n:.0%})"
          f" | two or more {seg_count[2]} ({seg_count[2]/n:.0%})")
    if lengths:
        lengths.sort(); print(f"segment length (frames): min {lengths[0]} median {lengths[len(lengths)//2]} max {lengths[-1]}")
    print(f"accuracy, live path (longest segment): {live_ok}/{live_n} = {live_ok/max(live_n,1):.1%}")
    print(f"accuracy, whole clip (no segmentation): {full_ok}/{n} = {full_ok/n:.1%}")


if __name__ == "__main__":
    main()
