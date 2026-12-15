#!/bin/bash
# GPU self-training experiment (potted meat can, YCB-V), reduced schedule:
#  1. DOPE inference with the initial (synthetic-data) weights on the YCB-V
#     test sequences 0049, 0053, 0059;
#  2. export the bundled SLAM-aided pseudo labels (Hybrid_1 by default) on the
#     downloaded training frames to DOPE train2 data;
#  3. fine-tune the initial weights with experiments/ycbv/train2/train.py;
#  4. re-run inference with the fine-tuned weights and compare ADD AUC.
# Needs frames fetched with docker/fetch_ycbv.py into $DATA (test/ and
# train_real/) and the BOP eval models in $DATA/models_eval.
#
# Usage (inside the image, with --gpus all --shm-size 8g):
#   INIT=/w/net_meat_original_14.pth DATA=/data OUT=/out EPOCHS=10 BATCH=24 \
#     bash docker/run_selftrain.sh
set -eo pipefail
cd "$(dirname "$0")/.."
: "${INIT:?set INIT to the initial DOPE weights}"
: "${DATA:?set DATA to the fetched YCB-V frames}"
OUT=${OUT:-$(mktemp -d)}
LABELS=${LABELS:-experiments/ycbv/pseudo_labels/010_potted_meat_can_16k/Hybrid_1}
EPOCHS=${EPOCHS:-10}
BATCH=${BATCH:-24}
WORKERS=${WORKERS:-8}
TEST_SEQS=${TEST_SEQS:-"49 53 59"}
mkdir -p "$OUT"

infer() {  # weights tag
  for s in $TEST_SEQS; do
    [ -f "$OUT/pred/$2/$(printf %04d "$s").txt" ] && continue
    python3 docker/dope_infer.py --weights "$1" --obj meat --seq "$s" \
      --scene-dir "$DATA/test/$(printf %06d "$s")" --out "$OUT/pred/$2" \
      2>&1 | grep '^\[infer\]'
  done
}

echo "[selftrain] 1/4 inference with the initial weights"
infer "$INIT" initial

echo "[selftrain] 2/4 export pseudo labels from $LABELS"
python3 docker/export_labels.py --labels "$LABELS" \
  --frames "$DATA/train_real" --out "$OUT/train_data" | tail -n 1

echo "[selftrain] 3/4 fine-tuning: $EPOCHS epochs, batch $BATCH"
start=$(date +%s)
python3 -m torch.distributed.launch --nproc_per_node=1 \
  docker/train_dope.py --network dope --net "$INIT" \
  --data "$OUT"/train_data/* --epochs "$EPOCHS" --batchsize "$BATCH" \
  --lr 0.0001 --workers "$WORKERS" --outf "$OUT/train" --manualseed 1 \
  --loginterval 50 2>&1 | grep -E "Train Epoch|ready|training data" \
  | tee "$OUT/train.log"
echo "[selftrain] training took $(( ($(date +%s) - start) / 60 )) min"
last=$(ls "$OUT"/train/net_epoch_*.pth | sort | tail -n 1)

echo "[selftrain] 4/4 inference with the self-trained weights ($last)"
infer "$last" selftrained

python3 docker/add_eval.py --models "$DATA/models_eval" --obj spam \
  --seqs $TEST_SEQS --models-dirs Initial Hybrid_1 \
  --pred initial_ours="$OUT/pred/initial" \
  selftrained_ours="$OUT/pred/selftrained" | tee "$OUT/add.log"
python3 - "$OUT/add.log" <<'EOF'
import re
import sys
auc = {}
for line in open(sys.argv[1]):
    m = re.match(r"\[add\] (\S+)\s+ADD AUC ([\d.]+)", line)
    if m:
        auc[m.group(1)] = float(m.group(2))
ours = auc["selftrained_ours"] - auc["initial_ours"]
paper = auc["Hybrid_1"] - auc["Initial"]
print("[selftrain] ADD AUC gain: ours %+.1f (%.1f -> %.1f); bundled authors' "
      "predictions %+.1f; paper Fig. 4 %+.1f (42.27 -> 55.66)"
      % (ours, auc["initial_ours"], auc["selftrained_ours"], paper,
         55.66 - 42.27))
print("[selftrain] RESULT: %s" % ("PASS" if ours > 0 else "FAIL"))
EOF
