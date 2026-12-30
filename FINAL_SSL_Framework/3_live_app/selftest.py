#!/usr/bin/env python3
"""Check that a fresh install behaves exactly like the original machine.

  1. MediaPipe models load and run (on a blank frame).
  2. The trained classifier loads and gives the SAME predictions/probabilities as
     recorded on the original machine for 6 sample clips (landmarks only, no video).

    python selftest.py            # check
    python selftest.py --record   # (maintainers) re-record tests/expected.json after retraining
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from pipeline import LandmarkDetector, SignClassifier, letterbox

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = os.path.join(HERE, "tests", "expected.json")
TOL = 1e-3   # probability tolerance (CPU math differs slightly between machines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    ok = True

    det = LandmarkDetector()
    pose, left, right = det(letterbox(np.zeros((480, 640, 3), np.uint8)))
    print(f"[1] MediaPipe models loaded; blank frame -> person found: {not np.isnan(pose[0, 0])} (expected False)")
    ok &= bool(np.isnan(pose[0, 0]))

    clf = SignClassifier()
    print(f"[2] classifier loaded: {len(clf.classes)} signs")
    got = {}
    for f in sorted(glob.glob(os.path.join(HERE, "tests", "samples", "*.npz"))):
        d = np.load(f)
        got[os.path.basename(f)[:-4]] = clf(d["pose"], d["left_hand"], d["right_hand"], k=3)

    if a.record:
        json.dump(got, open(EXPECTED, "w"), indent=1)
        print(f"recorded {EXPECTED}")
        return 0

    exp = json.load(open(EXPECTED))
    for name, res in got.items():
        e = exp[name]
        same_labels = [l for l, _ in res] == [l for l, _ in e]
        max_diff = max(abs(p - q) for (_, p), (_, q) in zip(res, e))
        good = same_labels and max_diff <= TOL
        ok &= good
        print(f"    {'OK ' if good else 'BAD'} {name:10s} -> {res[0][0]} {res[0][1]:.1%}  (max prob diff {max_diff:.1e})")
    print("\nALL CHECKS PASSED" if ok else "\nSELFTEST FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
