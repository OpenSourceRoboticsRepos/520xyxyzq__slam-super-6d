#!/usr/bin/env python3
"""Run the repo's DOPE inference (experiments/ycbv/inference) on BOP-layout
YCB-V frames (<scene>/rgb/NNNNNN.png) and save TUM predictions whose stamps
are (frame_id - 1) / 10, as in the repo's result files. Frames may be a
subset of the sequence (the repo's inference.py derives stamps from the list
position instead, which only works on complete sequences).

Usage: dope_infer.py --weights W.pth --obj meat --scene-dir <data>/test/000059
                     --seq 59 --out OUT_DIR
"""
import argparse
import glob
import importlib.util
import os
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
INF = os.path.join(ROOT, "experiments", "ycbv", "inference")
sys.path.insert(0, INF)

# inference.py shares its name with the inference/ package next to it
_spec = importlib.util.spec_from_file_location(
    "dope_inference", os.path.join(INF, "inference.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
DopeNode = _mod.DopeNode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--obj", default="meat",
                    help="key in config_pose.yaml: meat, cracker, sugar")
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(os.path.join(INF, "config_inference", "config_pose.yaml")) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    config["weights"] = {args.obj: args.weights}
    cam = "camera_info.yaml" if args.seq < 60 else "camera_info_ycb2.yaml"
    with open(os.path.join(INF, "config_inference", cam)) as f:
        camera_info = yaml.load(f, Loader=yaml.FullLoader)
    imgs = sorted(glob.glob(os.path.join(args.scene_dir, "rgb", "*.png")))
    assert imgs, "no images in %s" % args.scene_dir
    devnull = open(os.devnull, "w")
    stdout, sys.stdout = sys.stdout, devnull
    node = DopeNode(config, new=True)
    rows, t0 = [], time.time()
    for path in imgs:
        stamp = (int(os.path.basename(path)[:6]) - 1) / 10.0
        frame = cv2.imread(path)[..., ::-1].copy()
        rows.append(node.image_callback(frame, camera_info, stamp=stamp,
                                        output_folder=args.out))
    sys.stdout = stdout
    os.makedirs(args.out, exist_ok=True)
    rows = np.array(rows)
    np.savetxt(os.path.join(args.out, "%04d.txt" % args.seq), rows,
               fmt=["%.1f"] + ["%.12f"] * 7)
    det = np.any(rows[:, 1:] != 0, axis=1).mean() * 100
    print("[infer] seq %04d: %d frames, detected %.0f%%, %.1f fps" %
          (args.seq, len(rows), det, len(rows) / (time.time() - t0)))


if __name__ == "__main__":
    main()
