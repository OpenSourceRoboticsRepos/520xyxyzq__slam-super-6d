# CLAUDE.md

## What this is

SLAM-Super-6D (Lu et al., IROS 2022, "SLAM-Supported Self-Training for 6D Object
Pose Estimation"). Per-video pose graphs combine camera odometry (ORB-SLAM3) with
DOPE object pose predictions; a robust PGO with automatic covariance tuning (ACT)
yields consistent object poses that pseudo-label the robot's images, and DOPE is
fine-tuned on them (self-training). Python: GTSAM 4.1.1, PyTorch.

## Layout

- `src/pseudo_labeler.py`: PGO + ACT (`--joint`), robust kernels (`-k`: 0 L2, 2 Cauchy,
  3 Geman-McClure, 4 Huber, 7 DCE), labelling modes (`-m`: 0 SLAM, 1 Inlier, 2 Hybrid,
  3 PoseEval). Hybrid/PoseEval need YCB-V images and the PoseRBPF auto-encoder
  (`src/pose_eval.py`, `src/networks/`, weights not bundled).
- `src/label_eval.py`: projected-cuboid pixel error of labels vs ground truth.
- `experiments/ycbv/`: bundled ORB-SLAM3 odometry (`odom/results`), DOPE predictions per
  object/model (`inference/<obj>/<Initial|Inlier_k|PoseEval_k|Hybrid_k>/<seq>.txt`), GT
  (`inference/<obj>/ground_truth`), pseudo labels (`pseudo_labels/`), DOPE inference
  (`inference/inference.py`) and training (`train2/train.py`, from NVIDIA DOPE).
- `supplement/`: the authors' numbers for Table I, Fig. 4/5, Tab. V.
- TUM files: stamp = (frame index - 1) / 10; all-zero line = missed detection.
  Object poses are in the DOPE object frame (`_ycb_original.json`, whose
  `fixed_model_transform` is in cm, rotation block scaled by 100).

## Docker (replication)

- `Dockerfile`: python:3.8-slim + torch 1.12.1+cu113, gtsam 4.1.1, evo 1.15.
- `docker/run_demo.sh` (default CMD, CPU, ~3 min): README pseudo-labelling example
  (identical labels), Table I for the potted meat can, ADD AUC of the bundled
  predictions on the YCB-V test sequences; prints `[demo] RESULT: PASS|FAIL`.
- `docker/table1.py`, `docker/add_eval.py`: Table I and Fig. 4 metrics.
- `docker/fetch_ycbv.py`: HTTP-range download of single frames from the BOP YCB-V zips
  on Hugging Face (also the split train_real archive), so no 100 GB download is needed.
- `docker/dope_infer.py`: DOPE inference on BOP-layout frames (stamps from frame ids).
- `docker/export_labels.py`: pseudo labels -> DOPE train2 data.
- `docker/run_selftrain.sh`: GPU experiment (initial inference, fine-tune on pseudo labels,
  re-evaluate).

```
docker build -t osrr/520xyxyzq__slam-super-6d:demo .
docker run --rm osrr/520xyxyzq__slam-super-6d:demo
```

Upstream bug: `pseudo_labeler.py --gt_obj` crashes (`args.obj + "_16k"` on a list);
`docker/table1.py` calls the classes directly instead.
