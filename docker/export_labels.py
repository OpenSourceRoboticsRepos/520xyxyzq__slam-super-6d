#!/usr/bin/env python3
"""Turn TUM pseudo-label files (<seq>_obj0.txt) into DOPE train2 training data
(png + json per frame), using the cuboid/projection/json helpers of
experiments/ycbv/dope_export.py, for BOP-layout frames
(train_real/<scene>/rgb).

Differences from dope_export.py / generate_data.sh, needed for a frame subset:
labels whose frame was not downloaded are skipped, the frame index is
round(10 * stamp) (dope_export.py truncates, which can pick the previous frame
for stamps such as 2.3), and seqs >= 60 use the second YCB-V camera.

Usage: export_labels.py --labels DIR --frames <data>/train_real --out OUT
                        [--obj 010] [--hard]
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments", "ycbv"))

from dope_export import (add_cuboid, data2DictNew, matchObjName,  # noqa: E402
                         project_cuboid, read_poses)

INTR1 = [1066.778, 1067.487, 312.9869, 241.3109, 0]
INTR2 = [1077.836, 1078.189, 323.7872, 279.6921, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--obj", default="010")
    ap.add_argument("--hard", action="store_true",
                    help="duplicate hard examples (<seq>_obj0_hard.txt)")
    args = ap.parse_args()
    ycb_json = os.path.join(ROOT, "experiments", "ycbv", "_ycb_original.json")
    with open(ycb_json) as f:
        meta = json.load(f)
    full = matchObjName(args.obj, ycb_json)
    dim = meta["exported_objects"][
        meta["exported_object_classes"].index(full)]["cuboid_dimensions"]
    total = 0
    for lab in sorted(glob.glob(os.path.join(args.labels, "*_obj0.txt"))):
        seq = int(os.path.basename(lab)[:4])
        intr = INTR1 if seq < 60 else INTR2
        stamps, trans, quats = read_poses(lab)
        hard = set()
        hf = lab[:-4] + "_hard.txt"
        if args.hard and os.path.exists(hf) and os.path.getsize(hf) > 0:
            hard = {round(float(s), 1) for s in np.atleast_1d(np.loadtxt(hf))}
        out = os.path.join(args.out, "%04d" % seq)
        os.makedirs(out, exist_ok=True)
        n = 0
        for t, tr, q in zip(stamps, trans, quats):
            fid = int(round(t * 10)) + 1
            img = os.path.join(args.frames, "%06d" % seq, "rgb",
                               "%06d.png" % fid)
            if not os.path.exists(img):
                continue
            cub = add_cuboid(tr, q, dim, new=True)
            d = data2DictNew(args.obj, tr.copy(), q, cub,
                             project_cuboid(cub, intr))
            names = ["%06d" % fid]
            if round(float(t), 1) in hard:
                names.append("%06d_hard" % fid)
            for name in names:
                shutil.copyfile(img, os.path.join(out, name + ".png"))
                with open(os.path.join(out, name + ".json"), "w") as f:
                    json.dump(d, f)
                n += 1
        total += n
        print("[export] seq %04d: %d training images" % (seq, n))
    print("[export] total %d training images in %s" % (total, args.out))


if __name__ == "__main__":
    main()
