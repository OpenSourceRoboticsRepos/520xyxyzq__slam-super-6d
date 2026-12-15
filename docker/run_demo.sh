#!/bin/bash
# Headless CPU demo of SLAM-Super-6D on the data bundled in the repository:
#  1. ACT pseudo-labelling (robust PGO with automatic covariance tuning) of
#     YCB-V sequence 0002 from the bundled ORB-SLAM3 odometry and Initial DOPE
#     predictions, compared with the bundled reference labels (README example).
#  2. Table I: six robust PGO methods on the 20 potted-meat-can sequences,
#     median pseudo-label errors compared with supplement/Table 1.
#  3. Fig. 4: ADD AUC of the bundled Initial / self-trained DOPE predictions on
#     the YCB-V test sequences (needs the 3 YCB-V eval models, ~1 MB, fetched
#     from the BOP Hugging Face mirror).
# Set DEMO_OBJS="spam cracker sugar" for all three objects (about 6 minutes).
set -eo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT_DIR:-$(mktemp -d)}
DATA=${DATA_DIR:-$OUT/data}
OBJS=${DEMO_OBJS:-spam}
mkdir -p "$OUT/labels" "$DATA"
status=PASS

echo "[demo] 1/3 ACT pseudo-labelling of YCB-V 0002 (Inlier mode)"
python3 src/pseudo_labeler.py --joint --optim 1 --mode 1 \
  --dets experiments/ycbv/inference/010_potted_meat_can_16k/Initial/0002.txt \
  --odom experiments/ycbv/odom/results/0002.txt --out "$OUT/labels/" 2>&1 \
  | grep -v -i warn || true
python3 - "$OUT/labels/0002_obj0.txt" \
  experiments/ycbv/pseudo_labels/010_potted_meat_can_16k/Inlier_1/0002_obj0.txt <<'EOF' || status=FAIL
import sys
import numpy as np
a, b = np.loadtxt(sys.argv[1]), np.loadtxt(sys.argv[2])
same = a.shape == b.shape and np.allclose(a, b, atol=1e-4)
print("[demo] labels: %d frames (reference %d), identical: %s, max |diff| %.2e"
      % (len(a), len(b), same, np.abs(a - b).max() if a.shape == b.shape else -1))
sys.exit(0 if same else 1)
EOF

echo "[demo] 2/3 Table I (robust PGO comparison) for: $OBJS"
python3 docker/table1.py --objs $OBJS --out "$OUT/table1" 2>&1 \
  | grep -v -i warn | tee "$OUT/table1.log"
grep -q "100% of cells within 1 px" "$OUT/table1.log" || status=FAIL

echo "[demo] 3/3 ADD AUC on YCB-V test sequences (bundled predictions)"
python3 docker/fetch_ycbv.py --zip ycbv_models --out "$DATA" --match \
  models_eval/obj_000002.ply models_eval/obj_000003.ply \
  models_eval/obj_000009.ply
for o in $OBJS; do
  python3 docker/add_eval.py --models "$DATA/models_eval" --obj "$o" \
    --models-dirs Initial Inlier_1 PoseEval_1 Hybrid_1 | tee -a "$OUT/add.log"
done
python3 - "$OUT/add.log" <<'EOF' || status=FAIL
import re
import sys
auc, obj = {}, None
for line in open(sys.argv[1]):
    m = re.match(r"\[add\] (\S+), test", line)
    if m:
        obj = m.group(1)
    m = re.match(r"\[add\] (\S+)\s+ADD AUC ([\d.]+)", line)
    if m:
        auc[(obj, m.group(1))] = float(m.group(2))
ok = True
for o in sorted({k[0] for k in auc}):
    gain = auc[(o, "Hybrid_1")] - auc[(o, "Initial")]
    print("[demo] %s: Initial %.1f -> self-trained (Hybrid) %.1f ADD AUC (%+.1f)"
          % (o, auc[(o, "Initial")], auc[(o, "Hybrid_1")], gain))
    ok &= gain > 0
sys.exit(0 if ok else 1)
EOF
echo "[demo] outputs in $OUT"
echo "[demo] RESULT: $status"
[ "$status" = PASS ]
