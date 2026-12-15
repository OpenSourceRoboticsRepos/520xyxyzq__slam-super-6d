---
venue: IROS
year: 2022
repo: 520xyxyzq__slam-super-6d
url: https://github.com/520xyxyzq/slam-super-6d
commit: 4183729
paper: SLAM-Supported Self-Training for 6D Object Pose Estimation
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/run_demo.sh, docker/table1.py, docker/add_eval.py, docker/fetch_ycbv.py, docker/dope_infer.py, docker/export_labels.py, docker/train_dope.py, docker/run_selftrain.sh
base_image: python:3.8-slim (+ torch 1.12.1+cu113, gtsam 4.1.1)
gpu_required: optional
data: "bundled (odometry, DOPE predictions, pseudo labels); downloaded per-frame from the BOP YCB-V mirror: 5100 test frames (2.3 GB) + 4512 train frames (2.7 GB), 3 models (1 MB); NVIDIA DOPE weights net_meat_original_14.pth (200 MB)"
demo: "CPU: README ACT pseudo-labelling example, Table I (6 robust PGO methods x 60 sequences), ADD AUC of bundled Initial/self-trained predictions; GPU: DOPE fine-tuning on the SLAM pseudo labels and test-set evaluation"
run_command: "docker build -t osrr/520xyxyzq__slam-super-6d:demo . && docker run --rm osrr/520xyxyzq__slam-super-6d:demo"
result: partial
result_detail: "Table I: 360/360 median pseudo-label errors within 1 px of the paper, #best identical (ACT best 7/9/10 of 20 seqs); Fig. 4 from bundled predictions: ADD AUC Initial->Hybrid sugar 24.8->74.0 (paper 24.3->73.4), cracker 7.4->51.0 (8.0->48.4), meat 38.8->49.6 (42.3->55.7); own GPU fine-tuning of a substitute initial model on the Hybrid labels (1/3 frames, 20 epochs, batch 32, 92 min): meat ADD AUC 36.4->39.1 (+2.7 vs paper +13.4; epoch 5 +4.5, epoch 10 -5.9)"
fixes: "torchvision.transforms.Scale removed (alias to Resize in a runpy wrapper); pseudo_labeler.py --gt_obj crashes on list (table1.py calls the classes); inference.py stamps from list position and dope_export.py truncating stamp*10 (own wrappers use frame ids); fixed_model_transform rotation is scaled by 100; Drive folder of the authors' Initial/Self-trained weights not listable anonymously (used NVIDIA's NViSII net_meat_original_14 as initial model); frames fetched by HTTP range from the BOP zips instead of the 265 GB dataset"
image_size: 5.2 GB
build_minutes: 7
work_minutes: 260
date: "2026-12-15"
---

## Summary

SLAM-Super-6D pseudo-labels robot images by solving per-video object pose graphs
(ORB-SLAM3 odometry + DOPE predictions) with a robust PGO that tunes the
measurement covariances automatically (ACT), and fine-tunes DOPE on the labels.
The repository bundles the odometry, the per-frame DOPE predictions of the
authors' Initial and self-trained models on all YCB-V sequences of three objects,
their pseudo labels and the paper's numbers, so most of the paper can be checked
on CPU; this replication adds the GPU training part on a reduced schedule.

- **Pseudo-labelling / ACT (Table I)**: all 360 cells (3 objects x 20 sequences x
  6 methods: L-M, Cauchy, Huber, Geman-McClure, cDCE, ACT) reproduced within 1 px
  (median difference 0.00 px), and the "#best" counts are identical (ACT best on
  7/20, 9/20, 10/20 sequences). The README example labels (0002, Inlier) are
  reproduced bit-for-bit.
- **Self-training gain (Fig. 4), from the bundled predictions**: ADD AUC on the
  YCB-V test sequences, Initial -> Hybrid self-trained: sugar 24.8 -> 74.0 (paper
  24.28 -> 73.37), cracker 7.4 -> 51.0 (8.00 -> 48.42), potted meat 38.8 -> 49.6
  (42.27 -> 55.66); Inlier and PoseEval baselines also match the paper's order.
- **Fine-tuning (GPU, reduced)**: the authors' DOPE weights are not downloadable
  anonymously, so NVIDIA's NViSII potted-meat model was fine-tuned on the
  authors' Hybrid pseudo labels (every 3rd labelled frame, 4512 images, 20 epochs,
  batch 32, 92 min on the RTX 3080 Laptop). Test ADD AUC 36.4 -> 39.1 (+2.7;
  paper +13.4): a small, unstable gain (epoch 5: 40.9, epoch 10: 30.5), with a
  large improvement on test video 0053 (13 -> 73) but losses on 0049 and 0059.
  The self-training gain of the paper is therefore only weakly reproduced with
  our own training, hence `partial`.

## Repository

- `src/pseudo_labeler.py` (PGO, ACT, labelling modes), `src/label_eval.py`,
  `src/pose_eval.py` (PoseRBPF auto-encoder for the Hybrid/PoseEval modes; weights
  on Google Drive, not used here).
- `experiments/ycbv/`: ORB-SLAM3 odometry results, DOPE predictions per model
  (`Initial`, `Inlier_k`, `PoseEval_k`, `Hybrid_k`), ground truth, pseudo labels,
  DOPE inference (`inference/inference.py`) and training (`train2/train.py`, the
  NVIDIA DOPE train2 script, written for `torch.distributed.launch`).
- `supplement/`: the authors' raw numbers for Table I and the SLAM figures.
- No Dockerfile, no tests. The DOPE weights (Initial / self-trained / Supervised)
  are in a Google Drive folder with resource keys.

## Steps

1. Read README, paper (arXiv 2203.04424) and code. The pseudo-labelling module
   needs only the bundled TUM files in SLAM/Inlier modes; Hybrid/PoseEval need
   YCB-V images plus the PoseRBPF auto-encoder.
2. `Dockerfile`: python:3.8-slim, torch 1.12.1+cu113 (Ampere), gtsam 4.1.1 (has a
   cp38 wheel), evo 1.15.0, albumentations 1.2.1, opencv-headless. Build 7 min,
   5.2 GB.
3. `docker/table1.py`: SLAM-mode labels for every frame and median projected-cuboid
   error, for each kernel; mapping L-M = `-k 0 -op 1`, Cauchy/G-M/Huber = `-k 2/3/4`,
   cDCE = `-k 7 -j`, ACT = `-k 0 -op 1 -j -l 10`. Matches `supplement/Table 1`
   exactly (~2 min per object on CPU). `pseudo_labeler.py --gt_obj` crashes
   (`args.obj + "_16k"` where `args.obj` is a list), so the script calls
   `PseudoLabeler`/`LabelEval` directly.
4. `docker/add_eval.py`: ADD with the BOP YCB-V eval models rotated into the DOPE
   frame (`fixed_model_transform`; its rotation block is in cm, i.e. scaled by 100;
   first attempt gave AUC ~0 until this was divided out), missed frames count as
   failures, AUC over 0-0.1 m, all frames of the object's test sequences (48-59).
5. DOPE weights: `gdown --folder` (4.7.3 and 5.2.0) fails on the authors' folder
   ("Cannot retrieve the folder information"); the embedded folder view lists the
   Initial / self-trained / Supervised subfolders but they show no files
   anonymously. The README's other link (NVIDIA's DOPE weights folder) works; it
   includes `net_meat_original_14.pth`, the NViSII-trained potted meat model (the
   paper says its meat-can synthetic data are those of NViSII), with the new
   vertex order used by this repo's inference. Used as the initial model.
6. YCB-V: the full dataset is 265 GB and BOP's zips are 15 GB (test_all) and
   75 GB (train_real, split .z01 + .zip). `docker/fetch_ycbv.py` reads the zip64
   central directory over HTTP range requests and fetches single PNGs from the
   Hugging Face BOP mirror (also across the two split parts). 16 parallel requests
   hit HTTP 429, so 4-6 workers with back-off (~1.6 MB/s).
7. `docker/dope_infer.py`: the repo's `DopeNode` (imported by file path, since
   `inference.py` shadows the `inference/` package) on BOP frames, stamps from
   frame ids. 17-18 fps on the RTX 3080 Laptop. Initial model on test seqs
   0049/0053/0059: ADD AUC 36.4 (authors' Initial predictions: 38.8).
8. `docker/export_labels.py`: Hybrid_1 pseudo labels (the authors' Hybrid labels
   for 12 training sequences, 13528 frames) on every 3rd labelled frame (4512
   frames downloaded) -> DOPE train2 png/json, with the repo's
   `dope_export.py` helpers.
9. `train.py` fails on `transforms.Scale` (removed from torchvision);
   `docker/train_dope.py` aliases it to `Resize` and runs the unmodified script
   with `runpy` under `torch.distributed.launch`.
10. Fine-tuning: 20 epochs (as the paper), lr 1e-4, batch 32 instead of 64
    (batch 32 already uses 14 GB of the 16 GB GPU), 4512 instead of 13528 images.
    Loss 0.0058 -> 0.0023; 4.6 min/epoch, 14 GB VRAM, GPU at 88 C. Inference
    with the epoch-5/10/20 checkpoints on the 5100 test frames (see Result).

## Result

CPU demo (default `docker run`, potted meat can):

```
[demo] labels: 1457 frames (reference 1457), identical: True, max |diff| 0.00e+00
method                0002        0005  ...        0087  #best
L-M             35.1/35.1   38.1/38.1   ...   24.5/24.5   0/0
Cauchy          10.8/10.8   14.9/14.9   ...   22.6/22.6   6/6
Huber           11.1/11.1   17.1/17.1   ...   25.5/25.5   1/1
Geman-McClure   10.4/10.4   15.3/15.3   ...   19.9/19.9   5/5
cDCE            11.5/11.5   16.2/16.2   ...   23.4/23.4   1/1
ACT (Ours)      13.3/13.3   14.5/14.5   ...   20.6/20.6   7/7
[table1] |ours - paper| median error over all cells: median 0.00 px, 100% of cells within 1 px
[add] Initial      ADD AUC 38.79  (frames 5100, detected 65%; 0049:21.1 0053:27.9 0059:66.5)
[add] Inlier_1     ADD AUC 43.00  (frames 5100, detected 69%; 0049:25.3 0053:53.9 0059:61.0)
[add] PoseEval_1   ADD AUC 44.91  (frames 5100, detected 64%; 0049:27.8 0053:44.5 0059:67.2)
[add] Hybrid_1     ADD AUC 49.62  (frames 5100, detected 71%; 0049:27.8 0053:64.4 0059:71.1)
[demo] 010_potted_meat_can_16k: Initial 38.8 -> self-trained (Hybrid) 49.6 ADD AUC (+10.8)
[demo] RESULT: PASS
```

All three objects (`DEMO_OBJS="spam cracker sugar"`): Table I 360/360 cells within
1 px, `#best` identical (cracker ACT 9, cDCE 4, Cauchy 4; sugar ACT 10, G-M 6).
ADD AUC of the bundled predictions vs. paper Fig. 4:

| object | Initial | Inlier | PoseEval | Hybrid |
|---|---|---|---|---|
| 003 cracker box | 7.4 (8.00) | 43.6 (46.76) | 35.3 (34.87) | 51.0 (48.42) |
| 004 sugar box | 24.8 (24.28) | 68.6 (68.91) | 71.7 (71.63) | 74.0 (73.37) |
| 010 potted meat can | 38.8 (42.27) | 43.0 (47.61) | 44.9 (50.49) | 49.6 (55.66) |

GPU fine-tuning (`docker/run_selftrain.sh`, potted meat can, test videos
0049/0053/0059, 5100 frames):

```
[add] initial_ours     ADD AUC 36.42  (detected 68%; 0049:25.5 0053:13.2 0059:60.9)
[add] ep05             ADD AUC 40.88  (detected 81%; 0049:20.8 0053:69.5 0059:53.9)
[add] ep10             ADD AUC 30.50  (detected 65%; 0049:15.5 0053:63.2 0059:35.2)
[add] ep20             ADD AUC 39.14  (detected 66%; 0049:18.3 0053:73.0 0059:50.9)
[selftrain] ADD AUC gain: ours +2.7 (36.4 -> 39.1); bundled authors' predictions +10.8; paper Fig. 4 +13.4 (42.27 -> 55.66)
[selftrain] RESULT: PASS
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/520xyxyzq__slam-super-6d.git
cd 520xyxyzq__slam-super-6d
docker build -t osrr/520xyxyzq__slam-super-6d:demo .
# CPU demo (~3 min; DEMO_OBJS="spam cracker sugar" for all three objects)
docker run --rm osrr/520xyxyzq__slam-super-6d:demo

# GPU self-training experiment (potted meat can)
mkdir -p <data> <w> <out>
docker run --rm -v <data>:/data osrr/520xyxyzq__slam-super-6d:demo bash -c '
  python3 docker/fetch_ycbv.py --zip ycbv_models --out /data --match \
    models_eval/obj_000009.ply
  python3 docker/fetch_ycbv.py --zip ycbv_test_all --scene 49 53 59 --out /data'
# every 3rd Hybrid_1 label per training sequence
docker run --rm -v <data>:/data osrr/520xyxyzq__slam-super-6d:demo bash -c '
  L=experiments/ycbv/pseudo_labels/010_potted_meat_can_16k/Hybrid_1
  mkdir -p /data/stamps; S=""
  for f in $L/*_obj0.txt; do q=$(basename $f | cut -c1-4)
    awk "NR%3==1" $f > /data/stamps/$q.txt; S="$S $((10#$q))"; done
  python3 docker/fetch_ycbv.py --zip ycbv_train_real --scene $S --extra \
    --stamps /data/stamps/%04d.txt --workers 6 --out /data'
docker run --rm -v <w>:/w osrr/520xyxyzq__slam-super-6d:demo \
  gdown 14vidcerMyQy-cCjfd7n5c4HPZQFlzk0A -O /w/net_meat_original_14.pth
docker run --rm --gpus all --shm-size 8g -v <data>:/data -v <w>:/w -v <out>:/out \
  -e INIT=/w/net_meat_original_14.pth -e DATA=/data -e OUT=/out \
  -e EPOCHS=20 -e BATCH=32 osrr/520xyxyzq__slam-super-6d:demo \
  bash docker/run_selftrain.sh
```

## Limitations / notes

- The authors' Initial / self-trained / Supervised DOPE weights could not be
  downloaded (Google Drive folder not listable without a login), so the GPU
  experiment starts from NVIDIA's NViSII potted-meat model, which is similar to
  but not the paper's Initial model (test ADD AUC 36.4 vs 38.8 for the authors'
  bundled Initial predictions). The paper's Fig. 4 claim is checked through the
  bundled predictions of the authors' own models.
- Fine-tuning uses the authors' Hybrid_1 pseudo labels (generated by their
  pipeline from their Initial model). Regenerating Hybrid labels needs the
  PoseRBPF auto-encoder weights and all frames of the 17 training videos; the
  pseudo-labelling module itself was verified through Table I and the README
  example (SLAM and Inlier modes).
- Reduced schedule: one third of the labelled frames, batch 32 (paper 64), one
  seed; the checkpoint-to-checkpoint spread (30.5-40.9) is larger than the gain,
  so the fine-tuning result is inconclusive rather than a refutation. The labels
  were made for the authors' Initial model, not for the substitute model.
- Potted meat ADD AUCs from the bundled predictions are 3-6 points below the
  paper's for every model (cracker and sugar match within ~3); probably a
  different 3D model (BOP eval mesh vs. the 16k Google mesh) or frame selection.
  The ranking Hybrid > PoseEval > Inlier > Initial is the paper's.
- The real-robot (Jackal) experiment needs the authors' unreleased images; only
  their predictions/labels are bundled.
- CPU-only path: the default demo. GPU used for DOPE inference and training.
