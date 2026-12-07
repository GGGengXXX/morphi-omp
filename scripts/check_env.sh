#!/usr/bin/env bash
# Preflight environment check across `ali` (Isaac Sim + LeRobot) and `B20Z` (SolarRenderer).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CFG="${1:-$ROOT_DIR/config.env}"
if [[ ! -f "$CFG" ]]; then
  echo "ERROR: Missing $CFG. Run: cp config.env.example config.env and edit your hosts." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$CFG"

echo "=== [1/2] Checking Simulation Host ($ALI_SSH_HOST) ==="
# shellcheck disable=SC2086
ssh $ALI_SSH_OPTS "$ALI_SSH_HOST" bash -s -- "$ALI_ASSET_DIR" "$ALI_LEROBOT_PY" "$ALI_REFERENCE_PKG" <<'EOF'
set -euo pipefail
ASSET_DIR="$1"; LEROBOT_PY="$2"; REF_PKG="$3"
echo "Host: $(hostname)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
df -h /tmp /mnt/workspace | tail -n +2
test -x "$LEROBOT_PY" && echo "[OK] LeRobot Python: $LEROBOT_PY" || echo "[MISSING] $LEROBOT_PY"
test -d "$REF_PKG/dataset" && echo "[OK] Reference schema pkg: $REF_PKG" || echo "[MISSING] $REF_PKG"
test -f "$ASSET_DIR/assets/morphic-v1.2-native-gripper/preview.usda" \
  && echo "[OK] Persisted MQ03 USD assets: $ASSET_DIR" \
  || echo "[WARN] Assets not found at $ASSET_DIR (sync them before running Isaac Sim)"
EOF

echo ""
echo "=== [2/2] Checking SolarRenderer Host ($B20Z_SSH_HOST) ==="
# shellcheck disable=SC2086
ssh $B20Z_SSH_OPTS "$B20Z_SSH_HOST" bash -s -- "$B20Z_SOLAR_ROOT" "$B20Z_SOLAR_PY" "$B20Z_H3_DIR" "$B20Z_CACHE_DIR" <<'EOF'
set -euo pipefail
SOLAR_ROOT="$1"; SOLAR_PY="$2"; H3_DIR="$3"; CACHE_DIR="$4"
echo "Host: $(hostname)"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv,noheader
df -h / /dev/shm | tail -n +2
test -x "$SOLAR_PY" && echo "[OK] SolarRenderer Python: $SOLAR_PY" || echo "[MISSING] $SOLAR_PY"
test -d "$SOLAR_ROOT/src" && echo "[OK] SolarRenderer repo: $SOLAR_ROOT (HEAD $(git -C "$SOLAR_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown))" || echo "[MISSING] $SOLAR_ROOT"
test -d "$H3_DIR" && echo "[OK] H3 checkpoint: $H3_DIR" || echo "[MISSING] $H3_DIR"
mkdir -p "$CACHE_DIR" && echo "[OK] Writable cache dir: $CACHE_DIR" || echo "[WARN] Cannot write $CACHE_DIR"
EOF

echo ""
echo "All preflight checks finished."
