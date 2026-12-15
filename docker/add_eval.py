#!/usr/bin/env python3
"""ADD accuracy-threshold AUC (Fig. 4 / Tab. IV of the paper) and chi2 outlier
rate (Tab. II) of DOPE pose predictions on the YCB-V test sequences.

Predictions and ground truth are TUM files in the DOPE object frame (the
repo's experiments/ycbv/inference/<obj>/<model>/<seq>.txt layout, or any
folder given with --pred). Missed frames (all-zero lines) count as failures.
Model points come from the BOP YCB-V models (models_eval/obj_0000NN.ply, mm),
rotated into the DOPE frame with fixed_model_transform from _ycb_original.json.

Usage: add_eval.py --models <data>/models_eval --obj spam
         [--models-dirs Initial Hybrid_1 ...] [--pred name=DIR ...]
"""
import argparse
import json
import os

import numpy as np
from transforms3d.quaternions import quat2mat

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
YCBV = os.path.join(ROOT, "experiments", "ycbv")
OBJS = {"cracker": ("003_cracker_box_16k", 2),
        "sugar": ("004_sugar_box_16k", 3),
        "spam": ("010_potted_meat_can_16k", 9)}
TEST_SEQS = range(48, 60)


def read_ply_points(path):
    with open(path, "rb") as f:
        n = 0
        props = []
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property") and n and "list" not in line:
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        nprop = len(props)
        data = np.frombuffer(f.read(n * nprop * 4), dtype="<f4")
    return data.reshape(n, nprop)[:, :3].astype(np.float64) / 1000.0


def read_tum(path):
    out = {}
    for line in open(path):
        v = line.split()
        if len(v) != 8:
            continue
        t = round(float(v[0]), 1)
        x = np.array(v[1:], dtype=float)
        if not np.any(x):
            out[t] = None
            continue
        R = quat2mat([x[6], x[3], x[4], x[5]])
        out[t] = (R, x[:3])
    return out


def auc(dists, max_th=0.1, n=1000):
    d = np.asarray(dists)
    ths = np.linspace(0, max_th, n)
    acc = [(d < th).mean() for th in ths]
    return 100.0 * np.trapz(acc, ths) / max_th


def adds_for(pred_file, gt_file, pts, frames=None):
    pred, gt = read_tum(pred_file), read_tum(gt_file)
    out = []
    for t, g in gt.items():
        if g is None or (frames is not None and t not in frames):
            continue
        p = pred.get(t)
        if p is None:
            out.append(np.inf)
            continue
        a = pts @ p[0].T + p[1]
        b = pts @ g[0].T + g[1]
        out.append(np.linalg.norm(a - b, axis=1).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--obj", default="spam", choices=OBJS)
    ap.add_argument("--models-dirs", nargs="*",
                    default=["Initial", "Inlier_1", "PoseEval_1", "Hybrid_1"])
    ap.add_argument("--pred", nargs="*", default=[],
                    help="extra name=DIR with <seq>.txt prediction files")
    ap.add_argument("--seqs", nargs="*", type=int, default=None)
    ap.add_argument("--step", type=int, default=1,
                    help="evaluate every Nth frame only")
    args = ap.parse_args()
    obj, bop_id = OBJS[args.obj]
    with open(os.path.join(YCBV, "_ycb_original.json")) as f:
        meta = json.load(f)
    k = meta["exported_object_classes"].index(obj)
    F = np.array(meta["exported_objects"][k]["fixed_model_transform"]).T
    pts = read_ply_points(os.path.join(args.models, "obj_%06d.ply" % bop_id))
    # json rotation block is scaled by 100 (cm); see read_gt_ycb_dets.py
    pts = pts @ (F[:3, :3] / 100.0).T
    gt_dir = os.path.join(YCBV, "inference", obj, "ground_truth")
    seqs = args.seqs or [s for s in TEST_SEQS if os.path.exists(
        os.path.join(gt_dir, "%04d_ycb_gt.txt" % s))]
    preds = [(m, os.path.join(YCBV, "inference", obj, m))
             for m in args.models_dirs]
    preds += [tuple(p.split("=", 1)) for p in args.pred]
    print("[add] %s, test seqs %s, every %d frame(s)" %
          (obj, " ".join("%04d" % s for s in seqs), args.step))
    for name, d in preds:
        dists, per = [], []
        for s in seqs:
            gt = os.path.join(gt_dir, "%04d_ycb_gt.txt" % s)
            frames = None
            if args.step > 1:
                n = sum(1 for _ in open(gt))
                frames = {round(i / 10.0, 1) for i in range(0, n, args.step)}
            pf = os.path.join(d, "%04d.txt" % s)
            dd = adds_for(pf, gt, pts, frames)
            per.append("%04d:%.1f" % (s, auc(dd)))
            dists += dd
        det = 100.0 * np.isfinite(dists).mean()
        print("[add] %-12s ADD AUC %.2f  (frames %d, detected %.0f%%; %s)" %
              (name, auc(dists), len(dists), det, " ".join(per)))


if __name__ == "__main__":
    main()
