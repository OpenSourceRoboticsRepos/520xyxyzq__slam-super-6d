#!/usr/bin/env python3
"""Reproduce Table I of the paper (robust PGO comparison via pseudo-label
error).

For each object and each of its 20 YCB-V sequences, solve the per-video pose
graph (ORB-SLAM3 odometry + Initial DOPE predictions bundled in the repo) with
six methods, compute SLAM-mode pseudo labels for all frames and their median
projected-cuboid error (pixels) against the YCB-V ground truth, then compare
with the authors' numbers in supplement/Table 1/<obj>/<method>.txt.

Usage: python3 docker/table1.py [--objs spam cracker sugar] [--out DIR]
"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from label_eval import LabelEval  # noqa: E402
from pseudo_labeler import PseudoLabeler  # noqa: E402

OBJS = {
    "cracker": "003_cracker_box_16k",
    "sugar": "004_sugar_box_16k",
    "spam": "010_potted_meat_can_16k",
}
# name in table: (supplement file, kernel, joint, lmd)
METHODS = [
    ("L-M", "Gaussian", 0, False),
    ("Cauchy", "Cauchy", 2, False),
    ("Huber", "Huber", 4, False),
    ("Geman-McClure", "G-M", 3, False),
    ("cDCE", "cDCE", 7, True),
    ("ACT (Ours)", "Ours_lmd10", 0, True),
]
INTR1 = [1066.778, 1067.487, 312.9869, 241.3109, 0]
INTR2 = [1077.836, 1078.189, 323.7872, 279.6921, 0]


def run_one(odom, det, gt, dim, intr, kernel, joint, out):
    pl = PseudoLabeler(odom, [det])
    with contextlib.redirect_stdout(io.StringIO()):
        if joint:
            pl.solveByIter([0.01], [0.01], [0.1], kernel, None, 1, lmd=10)
        else:
            pl.buildGraph([0.01], [0.01], [0.1], kernel, None)
            pl.solve(1)
        pl.saveData(out, [640, 480], intr, det_std=[0.1], mode=0)
    if len(pl._plabels_[0]) == 0:
        return float("nan")
    _, median, _ = LabelEval(pl._plabels_[0], gt, dim, intr).error()
    return median


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objs", nargs="+", default=["spam", "cracker", "sugar"])
    ap.add_argument("--out", default=os.environ.get("OUT_DIR"))
    args = ap.parse_args()
    out = args.out or tempfile.mkdtemp(prefix="table1_")
    os.makedirs(out, exist_ok=True)
    ycbv = os.path.join(ROOT, "experiments", "ycbv")
    with open(os.path.join(ycbv, "_ycb_original.json")) as f:
        meta = json.load(f)
    names = meta["exported_object_classes"]
    all_diff, wins_ok = [], 0
    for short in args.objs:
        obj = OBJS[short]
        dim = meta["exported_objects"][names.index(obj)]["cuboid_dimensions"]
        det_dir = os.path.join(ycbv, "inference", obj, "Initial")
        seqs = sorted(f[:4] for f in os.listdir(det_dir) if f.endswith(".txt"))
        res = {}
        for name, sup, kernel, joint in METHODS:
            meds = []
            for seq in seqs:
                intr = INTR1 if int(seq) < 60 else INTR2
                meds.append(run_one(
                    os.path.join(ycbv, "odom", "results", seq + ".txt"),
                    os.path.join(det_dir, seq + ".txt"),
                    os.path.join(ycbv, "inference", obj, "ground_truth",
                                 seq + "_ycb_gt.txt"),
                    dim, intr, kernel, joint, out + "/"))
            ref = np.loadtxt(os.path.join(ROOT, "supplement", "Table 1",
                                          short, sup + ".txt"))
            res[name] = (np.array(meds), ref[:, 3])
        # Print table and #best
        ours = np.vstack([r[0] for r in res.values()])
        refs = np.vstack([r[1] for r in res.values()])
        best_o = np.bincount(np.nanargmin(np.nan_to_num(ours, nan=1e9), 0),
                             minlength=len(METHODS))
        best_r = np.bincount(np.argmin(refs, 0), minlength=len(METHODS))
        print("\n== %s (median pseudo-label error, px; ours / paper) ==" % obj)
        head = " ".join("%11s" % s for s in seqs)
        print("%-14s %s  #best" % ("method", head))
        for i, name in enumerate(res):
            o, r = res[name]
            cells = " ".join("%5.1f/%-5.1f" % (a, b) for a, b in zip(o, r))
            print("%-14s %s  %d/%d" % (name, cells, best_o[i], best_r[i]))
            all_diff += list(np.abs(o - r))
        if np.argmax(best_o) == len(METHODS) - 1:
            wins_ok += 1
        np.savetxt(os.path.join(out, short + "_table1.txt"),
                   np.vstack([np.array(seqs, dtype=float), ours]), fmt="%.2f")
    diff = np.array(all_diff)
    print("\n[table1] |ours - paper| median error over all cells: "
          "median %.2f px, %.0f%% of cells within 1 px" %
          (np.nanmedian(diff), 100 * np.nanmean(diff < 1.0)))
    print("[table1] ACT has the most #best in %d/%d objects" %
          (wins_ok, len(args.objs)))


if __name__ == "__main__":
    main()
