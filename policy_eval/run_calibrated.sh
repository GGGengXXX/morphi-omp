#!/usr/bin/env bash
set -euo pipefail
fuser -k 18055/tcp 2>/dev/null || true
sleep 0.5
PYTHONPATH=/mnt/data/cpfs/b5/yeqingda/lerobot-subtask-trajectory/src \
HF_HUB_CACHE=/mnt/data/cpfs/b5/.cache/huggingface/hub \
HF_HUB_OFFLINE=1 \
/mnt/workspace/zgx/omp/pi05-runtime/venv/bin/python -u /tmp/omp-mq03-v12/policy_eval/policy_server.py --port 18055 >/tmp/ps_cal.log 2>&1 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true' EXIT
READY=0
for i in $(seq 1 90); do
  if curl -sf http://127.0.0.1:18055/health >/dev/null 2>&1; then
    READY=1
    break
  fi
  if [ $((i % 10)) -eq 0 ]; then
    echo "Waiting for policy_server (${i}s)..."
  fi
  sleep 1
done
if [ "$READY" -ne 1 ]; then
  cat /tmp/ps_cal.log
  exit 1
fi
echo "Policy server READY"
for cfg in "near_cal_pure 1.2 0.72 0.0 24.0" "near_cal_z12 1.2 0.72 -12.0 24.0"; do
  set -- $cfg
  NAME=$1; FRIC=$2; CSCALE=$3; DZ=$4; DUR=$5
  echo "================ RUNNING CALIBRATED: $NAME (fric=$FRIC, col_scale=$CSCALE, dz=${DZ}mm, dur=${DUR}s) ================"
  /dev/shm/abc130k_isaac51_ten_2x/RoboDojo/bin/python -u /tmp/omp-mq03-v12/policy_eval/run_closed_loop.py \
    --experience /mnt/workspace/zgx/abc130k/take_the_personal_care_products_out_of_the_canvas_bag/_run/stage4_five_20261118/ten_auto_2x/assets/five_bottle_render_l20.kit \
    --cal-json /tmp/omp-mq03-v12/pi05_omp/cal.json \
    --bottle-mode near --duration-s "$DUR" --replan-steps 10 \
    --friction "$FRIC" --bottle-col-scale "$CSCALE" --tcp-z-offset-mm "$DZ" \
    --out-dir "/tmp/omp-mq03-v12/policy_eval/$NAME"
done
