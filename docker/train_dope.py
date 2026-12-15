#!/usr/bin/env python3
"""Run experiments/ycbv/train2/train.py on current torchvision, where
transforms.Scale (used by train.py) no longer exists: alias it to Resize and
run the unmodified script. Launch with torch.distributed.launch as upstream:
  python3 -m torch.distributed.launch --nproc_per_node=1 \
      docker/train_dope.py --network dope --net INIT.pth --data DIR ...
"""
import os
import runpy
import sys

import torchvision.transforms as transforms

if not hasattr(transforms, "Scale"):
    transforms.Scale = transforms.Resize

TRAIN = os.path.join(os.path.dirname(os.path.dirname(
    os.path.realpath(__file__))), "experiments", "ycbv", "train2", "train.py")
sys.path.insert(0, os.path.dirname(TRAIN))
sys.argv[0] = TRAIN
runpy.run_path(TRAIN, run_name="__main__")
