#!/usr/bin/env bash
# Sync code from this repository to `ali` and `B20Z`, and link persisted MQ03 USD assets on `ali`.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CFG="${1:-$ROOT_DIR/config.env}"
if [[ ! -f "$CFG" ]]; then
  echo "ERROR: Missing $CFG. Run: cp config.env.example config.env" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$CFG"

echo "=== [1/2] Syncing OMP code & linking persisted USD assets on $ALI_SSH_HOST:$ALI_REPO_DIR ==="
COPYFILE_DISABLE=1 tar -C "$ROOT_DIR" -cf - \
  ground_trash planned_pick retarget_pick pi05_omp policy_eval render_mq03.py \
  --exclude='*.mp4' --exclude='*.zip' --exclude='*.log' \
  --exclude='policy_eval/omp_prod/solar_inputs' \
  --exclude='policy_eval/omp_prod/solar_outputs' \
  --exclude='policy_eval/omp_prod/multiscene_outputs' \
  --exclude='policy_eval/omp_prod/bind_test' \
  --exclude='policy_eval/omp_prod/qc' \
  --exclude='policy_eval/rollout_*' \
  --exclude='policy_eval/near_*' \
  --exclude='policy_eval/solar_smoke' \
  | ssh $ALI_SSH_OPTS "$ALI_SSH_HOST" bash -s -- "$ALI_REPO_DIR" "$ALI_ASSET_DIR" <<'EOF'
set -euo pipefail
REPO="$1"; ASSETS="$2"
mkdir -p "$REPO/omp_prod/scripts" "$REPO/omp_prod/cases" "$REPO/omp_prod/solar_inputs" "$REPO/omp_prod/solar_outputs"
tar -C "$REPO" -xf -
cp -f "$REPO"/policy_eval/omp_prod/*.py "$REPO/omp_prod/scripts/"
if [[ ! -e "$REPO/assets" ]]; then
  ln -s "$ASSETS/assets" "$REPO/assets"
fi
for f in replay.usda replay-before-contact.usda drop_inputs.npz links.npz measured.npz physx_drop.npz; do
  if [[ ! -e "$REPO/ground_trash/$f" && -f "$ASSETS/ground_trash/$f" ]]; then
    ln -s "$ASSETS/ground_trash/$f" "$REPO/ground_trash/$f"
  fi
done
chmod -R 777 "$REPO/omp_prod/cases" "$REPO/omp_prod/solar_inputs" 2>/dev/null || true
echo "[OK] $REPO ready (assets -> $(readlink -f "$REPO/assets"))"
EOF

echo "=== [2/2] Syncing SolarRenderer workers & prompts to $B20Z_SSH_HOST:$B20Z_WORK_DIR ==="
COPYFILE_DISABLE=1 tar -C "$ROOT_DIR/policy_eval/omp_prod" -cf - \
  batch_solar_b20z.py batch_solar_multiscene_b20z.py prompt_mq03_prod.txt \
  | ssh $B20Z_SSH_OPTS "$B20Z_SSH_HOST" bash -s -- "$B20Z_WORK_DIR" "$B20Z_CACHE_DIR" <<'EOF'
set -euo pipefail
WORK="$1"; CACHE="$2"
mkdir -p "$WORK/inputs" "$WORK/outputs" "$WORK/tmp" "$WORK/scenes" "$CACHE"
tar -C "$WORK" -xf -
echo "[OK] $WORK ready on $(hostname)"
EOF

echo "Sync complete."
