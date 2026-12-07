#!/usr/bin/env bash
# End-to-end OMP + SolarRenderer orchestrator across `ali` (Isaac Sim) and `B20Z` (SolarRenderer).
#
# Usage:
#   ./scripts/run_omp.sh check                     # Verify ali + B20Z environments & idle GPUs
#   ./scripts/run_omp.sh sync                      # Sync scripts & link persisted USD assets
#   ./scripts/run_omp.sh sim [batch1|batch2|batch3|batch4]
#                                                  # Plan + 480 Hz PhysX + 6-gate verification on ali
#   ./scripts/run_omp.sh render-struct <cases...>  # Render 1344x768x158 3-view structure videos on ali
#   ./scripts/run_omp.sh solar-render <ref_png> <cases...>
#                                                  # Relay structure videos to B20Z, multi-GPU SolarRenderer 4-step, relay back
#   ./scripts/run_omp.sh export <manifest_json> <pkg_name>
#                                                  # Export LeRobot v3 dataset & run native pi0.5 loader verification on ali
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CFG="${OMP_CONFIG:-$ROOT_DIR/config.env}"
if [[ ! -f "$CFG" ]]; then
  echo "ERROR: Missing $CFG. Run: cp config.env.example config.env" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$CFG"

CMD="${1:-help}"
shift || true

case "$CMD" in
  check)
    exec bash "$ROOT_DIR/scripts/check_env.sh" "$CFG"
    ;;

  sync)
    exec bash "$ROOT_DIR/scripts/sync_assets.sh" "$CFG"
    ;;

  sim)
    BATCH="${1:-batch1}"
    case "$BATCH" in
      batch1) PLAN_SCRIPT="make_batch_plans.py" ;;
      batch2) PLAN_SCRIPT="make_batch2_plans.py" ;;
      batch3) PLAN_SCRIPT="make_batch3_plans.py" ;;
      batch4) PLAN_SCRIPT="make_batch4_plans.py" ;;
      *) echo "Unknown batch '$BATCH' (choose batch1|batch2|batch3|batch4)" >&2; exit 1 ;;
    esac
    echo "=== Running $PLAN_SCRIPT -> 480 Hz PhysX -> 6-gate verification on $ALI_SSH_HOST ==="
    # shellcheck disable=SC2086
    ssh $ALI_SSH_OPTS "$ALI_SSH_HOST" bash -s -- "$ALI_REPO_DIR" "$PLAN_SCRIPT" <<'EOF'
set -euo pipefail
REPO="$1"; PLAN="$2"
cd "$REPO/planned_pick"
bash run_remote.sh "$REPO/omp_prod/scripts/$PLAN"
chmod -R 777 "$REPO/omp_prod/cases"
bash run_remote.sh isaac ../omp_prod/scripts/batch_execute_sim.py \
  --cases-dir "$REPO/omp_prod/cases" --skip-existing >"$REPO/omp_prod/exec_${PLAN%.py}.log" 2>&1
grep -c '^\[OK\]' "$REPO/omp_prod/exec_${PLAN%.py}.log" || true
bash run_remote.sh "$REPO/omp_prod/scripts/batch_verify_sim.py" \
  --cases-dir "$REPO/omp_prod/cases" --skip-existing --workers 6
EOF
    ;;

  render-struct)
    if [[ $# -lt 1 ]]; then
      echo "Usage: $0 render-struct <case1> [case2 ...]" >&2; exit 1
    fi
    CASES_STR="$*"
    echo "=== Rendering $# structure videos (1344x768x158) on $ALI_SSH_HOST ==="
    # shellcheck disable=SC2086
    ssh $ALI_SSH_OPTS "$ALI_SSH_HOST" bash -s -- "$ALI_REPO_DIR" "$CASES_STR" <<'EOF'
set -euo pipefail
REPO="$1"; shift
CASES="$*"
mkdir -p "$REPO/omp_prod/solar_inputs"
chmod 777 "$REPO/omp_prod/solar_inputs"
cd "$REPO/planned_pick"
bash run_remote.sh isaac ../omp_prod/scripts/batch_render_views.py \
  --cases-dir "$REPO/omp_prod/cases" \
  --out-dir "$REPO/omp_prod/solar_inputs" \
  --skip-existing --cases $CASES >"$REPO/omp_prod/render_struct.log" 2>&1
grep -E '^\[(RENDERED|SKIP)\]' "$REPO/omp_prod/render_struct.log" || true
EOF
    ;;

  solar-render)
    if [[ $# -lt 2 ]]; then
      echo "Usage: $0 solar-render <local_ref_png> <case1> [case2 ...]" >&2; exit 1
    fi
    REF_PNG="$1"; shift
    CASES=("$@")
    test -f "$REF_PNG" || { echo "Missing reference image: $REF_PNG" >&2; exit 1; }
    REF_NAME="$(basename "$REF_PNG")"
    STRUCT_FILES=()
    SOLAR_FILES=()
    for c in "${CASES[@]}"; do
      STRUCT_FILES+=("structure_${c}.mp4")
      SOLAR_FILES+=("solar_${c}.mp4")
    done

    echo "=== [1/3] Uploading reference image & relaying ${#CASES[@]} structure videos to $B20Z_SSH_HOST ==="
    # shellcheck disable=SC2086
    cat "$REF_PNG" | ssh $B20Z_SSH_OPTS "$B20Z_SSH_HOST" "mkdir -p '$B20Z_WORK_DIR/inputs' '$B20Z_WORK_DIR/outputs' '$B20Z_WORK_DIR/tmp' '$B20Z_CACHE_DIR' && cat > '$B20Z_WORK_DIR/$REF_NAME'"
    # shellcheck disable=SC2086
    ssh $ALI_SSH_OPTS "$ALI_SSH_HOST" "tar -C '$ALI_REPO_DIR/omp_prod/solar_inputs' -cf - ${STRUCT_FILES[*]}" \
      | ssh $B20Z_SSH_OPTS "$B20Z_SSH_HOST" "tar -C '$B20Z_WORK_DIR/inputs' -xf -"

    echo "=== [2/3] Running multi-GPU SolarRenderer 4-step on $B20Z_SSH_HOST (GPUs: $B20Z_GPUS) ==="
    IFS=',' read -r -a GPU_ARR <<< "$B20Z_GPUS"
    N_GPU="${#GPU_ARR[@]}"
    # Round-robin shard cases across configured idle GPUs
    # shellcheck disable=SC2086
    ssh $B20Z_SSH_OPTS "$B20Z_SSH_HOST" bash -s -- \
      "$B20Z_WORK_DIR" "$B20Z_CACHE_DIR" "$B20Z_SOLAR_PY" "$B20Z_H3_DIR" "$B20Z_CONTROL_LORA" "$B20Z_FEWSTEP_LORA" "$REF_NAME" "$B20Z_GPUS" "${CASES[@]}" <<'EOF'
set -euo pipefail
WORK="$1"; CACHE="$2"; PY="$3"; H3="$4"; CTRL="$5"; FEW="$6"; REF="$7"; GPUS_CSV="$8"; shift 8
ALL_CASES=("$@")
IFS=',' read -r -a GPUS <<< "$GPUS_CSV"
NG="${#GPUS[@]}"
export TMPDIR="$WORK/tmp"
PIDS=()
for idx in "${!GPUS[@]}"; do
  g="${GPUS[$idx]}"
  SHARD=()
  for i in "${!ALL_CASES[@]}"; do
    if (( i % NG == idx )); then SHARD+=("${ALL_CASES[$i]}"); fi
  done
  if (( ${#SHARD[@]} == 0 )); then continue; fi
  SEED=$((1000 + idx * 100))
  CUDA_VISIBLE_DEVICES="$g" "$PY" "$WORK/batch_solar_b20z.py" \
    --h3 "$H3" --control "$CTRL" --fewstep "$FEW" \
    --input-dir "$WORK/inputs" --cache-dir "$CACHE" --out-dir "$WORK/outputs" \
    --first "$WORK/$REF" --prompt "$WORK/prompt_mq03_prod.txt" \
    --device cuda:0 --attention-backend _native_cudnn --skip-existing \
    --seed-base "$SEED" --cases "${SHARD[@]}" >"$WORK/gpu_${g}.log" 2>&1 &
  PIDS+=("$!")
done
RC=0
for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
tail -n 3 "$WORK"/gpu_*.log || true
exit "$RC"
EOF

    echo "=== [3/3] Relaying ${#CASES[@]} rendered photoreal videos back to $ALI_SSH_HOST ==="
    # shellcheck disable=SC2086
    ssh $B20Z_SSH_OPTS "$B20Z_SSH_HOST" "tar -C '$B20Z_WORK_DIR/outputs' -cf - ${SOLAR_FILES[*]}" \
      | ssh $ALI_SSH_OPTS "$ALI_SSH_HOST" "mkdir -p '$ALI_REPO_DIR/omp_prod/solar_outputs' && tar -C '$ALI_REPO_DIR/omp_prod/solar_outputs' -xf - && ls '$ALI_REPO_DIR/omp_prod/solar_outputs'/solar_*.mp4 | wc -l"
    ;;

  export)
    if [[ $# -lt 2 ]]; then
      echo "Usage: $0 export <remote_manifest_json> <package_name>" >&2; exit 1
    fi
    MANIFEST="$1"; PKG_NAME="$2"
    echo "=== Exporting & verifying LeRobot v3 package $ALI_OUTPUT_ROOT/$PKG_NAME on $ALI_SSH_HOST ==="
    # shellcheck disable=SC2086
    ssh $ALI_SSH_OPTS "$ALI_SSH_HOST" bash -s -- \
      "$ALI_REPO_DIR" "$ALI_OUTPUT_ROOT/$PKG_NAME" "$MANIFEST" "$ALI_REFERENCE_PKG" "$ALI_LEROBOT_PY" "$ALI_LEROBOT_SRC" "$ALI_HF_CACHE" <<'EOF'
set -euo pipefail
REPO="$1"; PKG="$2"; MANIFEST="$3"; REF="$4"; PY="$5"; SRC="$6"; CACHE="$7"
export PYTHONPATH="$SRC"
export HF_HUB_CACHE="$CACHE"
export HF_HUB_OFFLINE=1
rm -rf "$PKG"
"$PY" "$REPO/omp_prod/scripts/export_solar_lerobot.py" \
  --manifest "$MANIFEST" --reference-pkg "$REF" --package "$PKG"
"$PY" "$REPO/omp_prod/scripts/verify_solar_lerobot.py" --package "$PKG"
du -sh "$PKG"
EOF
    ;;

  *)
    sed -n '2,15p' "$0"
    ;;
esac
