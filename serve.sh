#!/bin/bash
set -euo pipefail

# Unified launcher for Qwen3.8-Flash-Next Adaptive Serving (q38/unified-best, serve_adaptive.py).
# Works both natively inside the Moatgate TT container (skips nested podman & host lock dirs)
# and on bare-metal host systemd (launches a sibling TT podman container).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN_CONTAINER=0
if [[ -f /run/.containerenv || -f /.dockerenv ]]; then
  IN_CONTAINER=1
fi

CARDS="${MOATGATE_CARDS:-${TT_VISIBLE_DEVICES:-0,3,1,2}}"
PORT="${MOATGATE_BACKEND_PORT:-8091}"
IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
CNAME="moatgate-qwen38-adaptive-${PORT}"

IFS=',' read -r -a RAW_CARDS <<< "$CARDS"
CARD_ARR=()
for c in "${RAW_CARDS[@]}"; do
  c_trim="${c// /}"
  [[ -n "$c_trim" ]] && CARD_ARR+=("$c_trim")
done
NCARDS="${#CARD_ARR[@]}"
if [[ "$NCARDS" -ne 4 ]]; then
  echo "Qwen3.8-Flash-Next Adaptive requires 4 Blackhole cards (got $NCARDS in CARDS='$CARDS')" >&2
  exit 2
fi

# Canonical closed-ring order for 4x p150a: 0-3-1-2-0
sorted_cards="$(printf '%s\n' "${CARD_ARR[@]}" | sort -n | tr '\n' ',' | sed 's/,$//')"
if [[ "$sorted_cards" == "0,1,2,3" ]]; then
  CARDS="0,3,1,2"
  CARD_ARR=(0 3 1 2)
fi

MAX_CTX="${SERVE_MAX_CTX:-auto}"
DRAM_HEADROOM_GB="${SERVE_DRAM_HEADROOM_GB:-3.2}"
MAX_CTX_CAP="${SERVE_MAX_CTX_CAP:-1048576}"
DF2_MAX_B="${MOATGATE_DF2_MAX_B:-4}"
PLAIN_MAX_B="${MOATGATE_PLAIN_MAX_B:-32}"

# Resolve FP8 & DFlash2 model directories strictly from MOATGATE_MODEL_PATHS first, with clean fallbacks.
FP8_DIR=""
DF2_DIR=""
if [[ -n "${MOATGATE_MODEL_PATHS:-}" ]]; then
  IFS=':' read -r -a MPATHS <<< "$MOATGATE_MODEL_PATHS"
  for p in "${MPATHS[@]}"; do
    [[ -d "$p" ]] || continue
    low="${p,,}"
    if [[ "$low" == *"dflash"* ]]; then
      DF2_DIR="$p"
    elif [[ -f "$p/config.json" ]]; then
      FP8_DIR="$p"
    fi
  done
fi

if [[ -z "$FP8_DIR" ]]; then
  for cand in \
    "${MOATGATE_MODELS_DIR:-/data/models/hf}/Qwen/Qwen3.8-Flash-Next-FP8@main" \
    "/mnt/nvme/moatgate/data/models/hf/Qwen/Qwen3.8-Flash-Next-FP8@main" \
    "/mnt/nvme/llm-hf/qwen38-flash-next-fp8"; do
    if [[ -f "$cand/config.json" ]]; then
      FP8_DIR="$cand"
      break
    fi
  done
fi
if [[ -z "$DF2_DIR" ]]; then
  for cand in \
    "${MOATGATE_MODELS_DIR:-/data/models/hf}/incoai/Qwen3.8-Flash-Next-DFlash2@main" \
    "/mnt/nvme/moatgate/data/models/hf/incoai/Qwen3.8-Flash-Next-DFlash2@main" \
    "/mnt/nvme/llm-hf/qwen38-flash-next-dflash2"; do
    if [[ -f "$cand/model.safetensors" ]]; then
      DF2_DIR="$cand"
      break
    fi
  done
fi

if [[ ! -f "${FP8_DIR}/config.json" ]]; then
  echo "Qwen3.8-Flash-Next FP8 model directory not found: ${FP8_DIR:-unset}" >&2
  exit 3
fi
if [[ ! -f "${DF2_DIR}/model.safetensors" ]]; then
  echo "Qwen3.8-Flash-Next DFlash2 draft model not found: ${DF2_DIR:-unset}" >&2
  exit 3
fi

CACHE_DIR="${QWEN38_FN_CACHE_DIR:-}"
if [[ -z "$CACHE_DIR" ]]; then
  if [[ -d "/mnt/nvme/qwen38-flash-next-cache" ]]; then
    CACHE_DIR="/mnt/nvme/qwen38-flash-next-cache"
  elif [[ -n "${MOATGATE_CACHE_DIR:-}" ]]; then
    CACHE_DIR="${MOATGATE_CACHE_DIR}"
  else
    CACHE_DIR="/data/cache/qwen38-flash-next"
  fi
fi
WRITABLE_CACHE="${MOATGATE_CACHE_DIR:-$CACHE_DIR}"
if [[ -w "$CACHE_DIR" ]]; then
  WRITABLE_CACHE="$CACHE_DIR"
else
  mkdir -p "$WRITABLE_CACHE"
fi

PY_INNER="
import os, signal, sys
for p in (os.environ.get('FLASH_CODE_DIR', ''), os.environ.get('ADAPTER_DIR', ''), '/opt/qwen4/flash_next', '/opt/qwen4', '/w/model', '/w'):
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
import serve_adaptive as s

def _stop(signum, frame):
    br = getattr(s, 'BRIDGE', None)
    if br is not None:
        br.stop()
    else:
        raise SystemExit(0)

signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
s.main()
print('qwen38-flash-next: mesh closed', flush=True)
"

# ------------------------------------------------------------------ In-container native path
if [[ "$IN_CONTAINER" -eq 1 ]]; then
  CODE_DIR="${FLASH_CODE_DIR:-/opt/qwen4/flash_next}"
  [[ -d "$CODE_DIR" ]] || CODE_DIR="/w/model"
  MGD="${FLASH_MGD:-${CODE_DIR}/p5prep/mgd_1x4_ring_ink.textproto}"
  if [[ -n "${QWEN38_TT_METAL_HOME:-}" ]]; then
    TT_HOME="${QWEN38_TT_METAL_HOME}"
  elif [[ -d /opt/ep0/tt-metal ]]; then
    TT_HOME="/opt/ep0/tt-metal"
  else
    TT_HOME="${TT_METAL_HOME:-/home/container_app_user/tt-metal}"
  fi

  # Ensure /out symlink or cache dir exists for fl_unified_profile / flash_tp caches
  if [[ ! -e /out ]]; then
    ln -s "$CACHE_DIR" /out 2>/dev/null || true
  fi

  CHILD_PID=""
  CLEANED=0
  cleanup_container() {
    if [[ "$CLEANED" -eq 1 ]]; then
      return
    fi
    CLEANED=1
    trap - TERM INT EXIT
    if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
      kill -TERM "$CHILD_PID" 2>/dev/null || true
      wait "$CHILD_PID" 2>/dev/null || true
    fi
    echo "MOATGATE_CLOSED"
  }
  trap cleanup_container TERM INT EXIT

  unset LD_LIBRARY_PATH || true
  if [[ -f /home/container_app_user/tt-metal/python_env/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /home/container_app_user/tt-metal/python_env/bin/activate
  elif [[ -f /opt/venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /opt/venv/bin/activate
  fi

  export FLASH_MODEL="${FP8_DIR}"
  export FLASH_CODE_DIR="${CODE_DIR}"
  export ADAPTER_DIR="${SCRIPT_DIR}/adapter"
  export SERVE_MODEL_ID="qwen38-flash-next"
  export SERVE_TOK_PATH="${FP8_DIR}/tokenizer.json"
  export Q4_DF2_CFG="${DF2_DIR}/config.json"
  export Q4_DF2_CKPT="${DF2_DIR}/model.safetensors"
  export FLASH_ND=4
  export FLASH_MESH="1,4"
  export FLASH_MGD="${MGD}"
  export Q4_PRESET=off
  export MOATGATE_DF2_MAX_B="${DF2_MAX_B}"
  export MOATGATE_PLAIN_MAX_B="${PLAIN_MAX_B}"
  export TRACE_MB="${TRACE_MB:-160}"
  export TT_LOGGER_LEVEL="${TT_LOGGER_LEVEL:-Error}"
  export TT_METAL_HOME="${TT_HOME}"
  if [[ -d "${CACHE_DIR}/ttjit_q38fn_${CARDS//,/_}" && -w "${CACHE_DIR}/ttjit_q38fn_${CARDS//,/_}" ]]; then
    export TT_METAL_CACHE="${CACHE_DIR}/ttjit_q38fn_${CARDS//,/_}"
  else
    export TT_METAL_CACHE="${WRITABLE_CACHE}/ttjit_q38fn_${CARDS//,/_}"
  fi
  export TT_METAL_LOGS_PATH="${WRITABLE_CACHE}/ttlogs_q38fn_adaptive_${PORT}"
  export TT_METAL_INSPECTOR=0
  export PYTHONPATH="${TT_HOME}:${TT_HOME}/ttnn:${CODE_DIR}:${SCRIPT_DIR}/adapter:/opt/qwen4"
  export PYTHONDONTWRITEBYTECODE=1
  export ARCH_NAME=blackhole
  export TT_VISIBLE_DEVICES="${CARDS}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
  export OMP_WAIT_POLICY=PASSIVE
  export SERVE_HOST="127.0.0.1"
  export SERVE_PORT="${PORT}"
  export SERVE_MAX_CTX="${MAX_CTX}"
  export SERVE_DRAM_HEADROOM_GB="${DRAM_HEADROOM_GB}"
  export SERVE_MAX_CTX_CAP="${MAX_CTX_CAP}"
  export FLASH_CACHE_DIR="${CACHE_DIR}"

  mkdir -p "$TT_METAL_CACHE" "$TT_METAL_LOGS_PATH"
  python3 -u -c "$PY_INNER" &
  CHILD_PID=$!
  wait "$CHILD_PID"
  CHILD_PID=""
  exit 0
fi

# ------------------------------------------------------------------ Host bare-metal sibling podman path
MGD="/w/flash_next/p5prep/mgd_1x4_ring_ink.textproto"
ACQUIRED_LOCKS=()
POD_PID=""
CLEANED=0

cleanup() {
  if [[ "$CLEANED" -eq 1 ]]; then
    return
  fi
  CLEANED=1
  trap - TERM INT EXIT
  echo "Closing qwen38-adaptive container ${CNAME}..."
  podman stop -t 20 "$CNAME" >/dev/null 2>&1 || true
  if [[ -n "$POD_PID" ]]; then
    wait "$POD_PID" 2>/dev/null || true
  fi
  podman rm -f "$CNAME" >/dev/null 2>&1 || true
  for lk in "${ACQUIRED_LOCKS[@]}"; do
    rm -rf "$lk" || true
  done
  echo "MOATGATE_CLOSED"
}
trap cleanup TERM INT EXIT

for c in "${CARD_ARR[@]}"; do
  lk="/opt/ep0/card${c}.lock"
  if ! mkdir "$lk" 2>/dev/null; then
    echo "LOCK_BUSY $lk: $(cat "$lk/owner" 2>/dev/null || echo unknown)" >&2
    exit 98
  fi
  printf 'moatgate-qwen38-adaptive cards=%s port=%s df2_max_b=%s plain_max_b=%s %s\n' \
    "$CARDS" "$PORT" "$DF2_MAX_B" "$PLAIN_MAX_B" "$(date -Iseconds)" > "$lk/owner"
  ACQUIRED_LOCKS+=("$lk")
done

podman rm -f "$CNAME" >/dev/null 2>&1 || true

podman run --rm --name "$CNAME" --network=host \
  --ulimit memlock=-1:-1 --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v /opt/ep0/tt-metal:/opt/ep0/tt-metal:ro \
  -v /opt/ep0/topo4.py:/opt/ep0/topo4.py:ro \
  -v /opt/qwen4:/w \
  -v /opt/qwen4/flash_next:/w/model:ro \
  -v "${SCRIPT_DIR}/adapter/serve_adaptive.py:/w/serve_adaptive.py:ro" \
  -v "${CACHE_DIR}:/out" \
  -v "${DF2_DIR}:/models/df2:ro" \
  -v "${FP8_DIR}:/models/qwen4:ro" \
  -e "FLASH_MODEL=/models/qwen4" \
  -e "FLASH_CODE_DIR=/w/model" \
  -e "ADAPTER_DIR=/w" \
  -e "SERVE_MODEL_ID=qwen38-flash-next" \
  -e "SERVE_TOK_PATH=/models/qwen4/tokenizer.json" \
  -e "Q4_DF2_CFG=/models/df2/config.json" \
  -e "Q4_DF2_CKPT=/models/df2/model.safetensors" \
  -e "FLASH_ND=4" \
  -e "FLASH_MESH=1,4" \
  -e "FLASH_MGD=${MGD}" \
  -e "Q4_PRESET=off" \
  -e "MOATGATE_DF2_MAX_B=${DF2_MAX_B}" \
  -e "MOATGATE_PLAIN_MAX_B=${PLAIN_MAX_B}" \
  -e "TRACE_MB=${TRACE_MB:-160}" \
  -e "TT_LOGGER_LEVEL=Error" \
  -e "TT_METAL_HOME=/opt/ep0/tt-metal" \
  -e "TT_METAL_CACHE=/out/ttjit_q38fn_${CARDS//,/_}" \
  -e "TT_METAL_LOGS_PATH=/out/ttlogs_q38fn_adaptive_${PORT}" \
  -e "TT_METAL_INSPECTOR=0" \
  -e "PYTHONPATH=/opt/ep0/tt-metal:/opt/ep0/tt-metal/ttnn:/w/model:/w" \
  -e "PYTHONDONTWRITEBYTECODE=1" \
  -e "ARCH_NAME=blackhole" \
  -e "TT_VISIBLE_DEVICES=${CARDS}" \
  -e "OMP_NUM_THREADS=2" \
  -e "OMP_WAIT_POLICY=PASSIVE" \
  -e "SERVE_HOST=127.0.0.1" \
  -e "SERVE_PORT=${PORT}" \
  -e "SERVE_MAX_CTX=${MAX_CTX}" \
  -e "SERVE_DRAM_HEADROOM_GB=${DRAM_HEADROOM_GB}" \
  -e "SERVE_MAX_CTX_CAP=${MAX_CTX_CAP}" \
  -e "SERVE_PY_INNER=${PY_INNER}" \
  -w /w --user root --entrypoint bash "$IMG" -c \
  "unset LD_LIBRARY_PATH; source /home/container_app_user/tt-metal/python_env/bin/activate; exec python3 -u -c \"\$SERVE_PY_INNER\"" &

POD_PID=$!
wait "$POD_PID"
POD_PID=""
