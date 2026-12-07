#!/bin/bash
set -eu
cd "$(dirname "$0")"
p=/root/miniconda3/envs/RoboDojo
b=/dev/shm/abc130k_isaac51_ten_2x/RoboDojo/lib/python3.11/site-packages
u=$(ls -d "$b"/isaacsim/extscache/omni.usd.libs-*)
k=/mnt/workspace/zgx/abc130k/take_the_personal_care_products_out_of_the_canvas_bag/_run/stage4_five_20261118/ten_auto_2x
if [ "$1" = isaac ]; then
  shift
  entry=$1
  shift
  "$k/isaac_l20.sh" "$PWD/$entry" --experience "$k/assets/five_bottle_render_l20.kit" "$@"
else
  PYTHONPATH="$u:/tmp/omp-mq03-fcl" LD_LIBRARY_PATH="$p/lib:$u/bin:$b/isaacsim/kit:$b/omni/kernel" "$p/bin/python" "$@"
fi
