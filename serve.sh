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

CARDS="${MOATGATE_CARDS:-${TT_VISIBLE_DEVICES:-0,1,2,3}}"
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

# Closed-ring 4-card topology (override order via Q38_4C_RING_ORDER if needed)
if [[ -n "${Q38_4C_RING_ORDER:-}" ]]; then
  CARDS="${Q38_4C_RING_ORDER}"
  IFS=',' read -r -a CARD_ARR <<< "$CARDS"
fi

MAX_CTX="${SERVE_MAX_CTX:-auto}"
DRAM_HEADROOM_GB="${SERVE_DRAM_HEADROOM_GB:-4.6}"
MAX_CTX_CAP="${SERVE_MAX_CTX_CAP:-1310720}"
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
    "${MOATGATE_WEIGHTS_DIR:-}" \
    "${FLASH_MODEL:-}" \
    "${MOATGATE_MODELS_DIR:-/data/models/hf}/Qwen/Qwen3.8-Flash-Next-FP8@main"; do
    if [[ -n "$cand" && -f "$cand/config.json" ]]; then
      FP8_DIR="$cand"
      break
    fi
  done
fi
if [[ -z "$DF2_DIR" ]]; then
  for cand in \
    "${FLASH_DF2_DIR:-}" \
    "${MOATGATE_MODELS_DIR:-/data/models/hf}/incoai/Qwen3.8-Flash-Next-DFlash2@main"; do
    if [[ -n "$cand" && -f "$cand/model.safetensors" ]]; then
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

CACHE_DIR="${QWEN38_FN_CACHE_DIR:-${MOATGATE_CACHE_DIR:-/data/cache/qwen38-flash-next}}"
WRITABLE_CACHE="${MOATGATE_CACHE_DIR:-$CACHE_DIR}"
if [[ -w "$CACHE_DIR" ]]; then
  WRITABLE_CACHE="$CACHE_DIR"
else
  mkdir -p "$WRITABLE_CACHE"
fi

PY_INNER="
import os, signal, sys
for p in (os.environ.get('FLASH_CODE_DIR', ''), os.environ.get('ADAPTER_DIR', ''), os.environ.get('FLASH_WORK_DIR', ''), '/w/model', '/w'):
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
import serve_adaptive as s

def _stop(signum, frame):
    br = getattr(s, 'BRIDGE', None)
    if br is not None:
        br.stop()
    else:
        # Aborted during load before BRIDGE/mesh finished initializing:
        # mark stop requested and exit non-zero (128+signum) rather than SystemExit(0),
        # so the supervisor knows the mesh was not cleanly closed.
        req_stop = getattr(s, 'REQUEST_STOP', None)
        if req_stop is not None:
            req_stop.set()
        raise SystemExit(128 + signum)

signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
s.main()
print('qwen38-flash-next: mesh closed', flush=True)
"

# ------------------------------------------------------------------ In-container native path
if [[ "$IN_CONTAINER" -eq 1 ]]; then
  FLASH_WORK="${FLASH_WORK_DIR:-${SCRIPT_DIR}/engine}"
  CODE_DIR="${FLASH_CODE_DIR:-${SCRIPT_DIR}/engine}"
  [[ -d "$CODE_DIR" ]] || CODE_DIR="/w/model"
  MGD="${FLASH_MGD:-${CODE_DIR}/p5prep/mgd_1x4_ring_ink.textproto}"
  TT_HOME="${QWEN38_TT_METAL_HOME:-${TT_METAL_HOME:-/home/container_app_user/tt-metal}}"

  CHILD_PID=""
  CHILD_RC=1
  STOP_SIGNALLED=0
  CLEANED=0
  on_signal_container() {
    STOP_SIGNALLED=1
    cleanup_container 0
    exit "$CHILD_RC"
  }
  cleanup_container() {
    local exit_rc="${1:-$?}"
    if [[ "$CLEANED" -eq 1 ]]; then
      return
    fi
    CLEANED=1
    trap - TERM INT EXIT
    local clean=0
    if [[ "$STOP_SIGNALLED" -eq 1 ]]; then
      if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        CHILD_RC=0
        wait "$CHILD_PID" 2>/dev/null || CHILD_RC=$?
        if [[ "$CHILD_RC" -eq 0 ]]; then
          clean=1
        fi
      elif [[ "$CHILD_RC" -eq 0 ]]; then
        clean=1
      fi
    elif [[ "$exit_rc" -eq 0 && "$CHILD_RC" -eq 0 ]]; then
      clean=1
    fi
    if [[ "$clean" -eq 1 ]]; then
      echo "MOATGATE_CLOSED"
    fi
  }
  trap on_signal_container TERM INT
  trap 'cleanup_container $?' EXIT

  unset LD_LIBRARY_PATH || true
  if [[ -f "${PYTHON_ENV_DIR:-$TT_HOME/python_env}/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${PYTHON_ENV_DIR:-$TT_HOME/python_env}/bin/activate"
  elif [[ -f /home/container_app_user/tt-metal/python_env/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /home/container_app_user/tt-metal/python_env/bin/activate
  elif [[ -f /opt/venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /opt/venv/bin/activate
  fi

  export FLASH_MODEL="${FP8_DIR}"
  export FLASH_CODE_DIR="${CODE_DIR}"
  export FLASH_WORK_DIR="${FLASH_WORK}"
  export ADAPTER_DIR="${SCRIPT_DIR}/adapter"
  export SERVE_MODEL_ID="qwen38-flash-next"
  export SERVE_TOK_PATH="${FP8_DIR}/tokenizer.json"
  export Q4_DF2_CFG="${DF2_DIR}/config.json"
  export Q4_DF2_CKPT="${DF2_DIR}/model.safetensors"
  export FLASH_ND=4
  export FLASH_MESH="1,4"
  export FLASH_MGD="${MGD}"
  [[ -n "${MGD}" && -f "${MGD}" ]] && export TT_MESH_GRAPH_DESC_PATH="${MGD}"
  export Q4_DF2_CCL_TOPO="${Q4_DF2_CCL_TOPO:-linear}"
  export PFL_CCL_TOPO="${PFL_CCL_TOPO:-linear}"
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
  export PYTHONPATH="${TT_HOME}:${TT_HOME}/ttnn:${CODE_DIR}:${SCRIPT_DIR}/adapter:${FLASH_WORK}"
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
  export MOATGATE_CACHE_DIR="${CACHE_DIR}"
  export FLASH_CACHE_DIR="${CACHE_DIR}"
  export FLASH_TTCACHE="${CACHE_DIR}/ttcache"

  NATIVE_DIR="${WRITABLE_CACHE}/native"
  export MOATGATE_NATIVE_CACHE_DIR="${NATIVE_DIR}"
  mkdir -p "$TT_METAL_CACHE" "$TT_METAL_LOGS_PATH" "$FLASH_TTCACHE" "$NATIVE_DIR"
  if command -v gcc >/dev/null 2>&1; then
    _compile_native() {
      local src="$1" out="$2"; shift 2
      [[ -f "$src" ]] || return 0
      if [[ ! -f "$out" || "$src" -nt "$out" ]]; then
        local tmp="${out}.tmp.$$"
        gcc -O3 -march=native "$@" -shared -fPIC "$src" -o "$tmp" -lm && mv -f "$tmp" "$out" || { rm -f "$tmp"; echo "[serve.sh] WARN: precompile failed for $src" >&2; return 0; }
      fi
    }
    _compile_native "${CODE_DIR}/ple_fast.c" "${NATIVE_DIR}/libple_fast.so" -pthread
    _compile_native "${CODE_DIR}/setr.c" "${NATIVE_DIR}/libsetr.so"
    _compile_native "${CODE_DIR}/bfpmv.c" "${NATIVE_DIR}/libbfpmv.so" -fopenmp
  fi
  python3 -u -c "$PY_INNER" &
  CHILD_PID=$!
  CHILD_RC=0
  wait "$CHILD_PID" || CHILD_RC=$?
  CHILD_PID=""
  exit "$CHILD_RC"
fi

# ------------------------------------------------------------------ Host bare-metal sibling podman path
FLASH_WORK_HOST="${FLASH_WORK_DIR:-${SCRIPT_DIR}/engine}"
FLASH_CODE_HOST="${FLASH_CODE_DIR:-${SCRIPT_DIR}/engine}"
TT_HOME_HOST="${QWEN38_TT_METAL_HOME:-${TT_METAL_HOME:-/home/container_app_user/tt-metal}}"
MGD="${FLASH_MGD:-/w/model/p5prep/mgd_1x4_ring_ink.textproto}"
ACQUIRED_LOCKS=()
POD_PID=""
POD_RC=1
STOP_SIGNALLED=0
CLEANED=0

on_signal() {
  STOP_SIGNALLED=1
  cleanup 0
  exit "$POD_RC"
}

cleanup() {
  local exit_rc="${1:-$?}"
  if [[ "$CLEANED" -eq 1 ]]; then
    return
  fi
  CLEANED=1
  trap - TERM INT EXIT
  local clean=0
  if [[ "$STOP_SIGNALLED" -eq 1 ]]; then
    echo "Closing qwen38-adaptive container ${CNAME}..."
    podman stop -t 20 "$CNAME" >/dev/null 2>&1 || true
    if [[ -n "$POD_PID" ]]; then
      POD_RC=0
      wait "$POD_PID" 2>/dev/null || POD_RC=$?
      if [[ "$POD_RC" -eq 0 ]]; then
        clean=1
      fi
    elif [[ "$POD_RC" -eq 0 ]]; then
      clean=1
    fi
  elif [[ "$exit_rc" -eq 0 && "$POD_RC" -eq 0 ]]; then
    clean=1
  fi
  podman rm -f "$CNAME" >/dev/null 2>&1 || true
  for lk in "${ACQUIRED_LOCKS[@]}"; do
    rm -rf "$lk" || true
  done
  if [[ "$clean" -eq 1 ]]; then
    echo "MOATGATE_CLOSED"
  fi
}
trap on_signal TERM INT
trap 'cleanup $?' EXIT

LOCK_DIR="${MOATGATE_LOCK_DIR:-/var/run/moatgate}"
mkdir -p "$LOCK_DIR"
for c in "${CARD_ARR[@]}"; do
  lk="${LOCK_DIR}/card${c}.lock"
  if ! mkdir "$lk" 2>/dev/null; then
    echo "LOCK_BUSY $lk: $(cat "$lk/owner" 2>/dev/null || echo unknown)" >&2
    exit 98
  fi
  printf 'moatgate-qwen38-adaptive cards=%s port=%s df2_max_b=%s plain_max_b=%s %s\n' \
    "$CARDS" "$PORT" "$DF2_MAX_B" "$PLAIN_MAX_B" "$(date -Iseconds)" > "$lk/owner"
  ACQUIRED_LOCKS+=("$lk")
done

podman rm -f "$CNAME" >/dev/null 2>&1 || true

OPT_MOUNTS=()
[[ -d "$TT_HOME_HOST" ]] && OPT_MOUNTS+=(-v "${TT_HOME_HOST}:${TT_HOME_HOST}:ro")
[[ -n "${TT_TOPO_SCRIPT:-}" && -f "${TT_TOPO_SCRIPT}" ]] && OPT_MOUNTS+=(-v "${TT_TOPO_SCRIPT}:${TT_TOPO_SCRIPT}:ro")

podman run --rm --name "$CNAME" --network=host \
  --ulimit memlock=-1:-1 --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  "${OPT_MOUNTS[@]}" \
  -v "${FLASH_WORK_HOST}:/w" \
  -v "${FLASH_CODE_HOST}:/w/model:ro" \
  -v "${SCRIPT_DIR}/adapter/serve_adaptive.py:/w/serve_adaptive.py:ro" \
  -v "${CACHE_DIR}:/out" \
  -v "${DF2_DIR}:/models/df2:ro" \
  -v "${FP8_DIR}:/models/qwen4:ro" \
  -e "FLASH_MODEL=/models/qwen4" \
  -e "FLASH_CODE_DIR=/w/model" \
  -e "FLASH_WORK_DIR=/w" \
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
  -e "TT_METAL_HOME=${TT_HOME_HOST}" \
  -e "TT_METAL_CACHE=/out/ttjit_q38fn_${CARDS//,/_}" \
  -e "TT_METAL_LOGS_PATH=/out/ttlogs_q38fn_adaptive_${PORT}" \
  -e "MOATGATE_CACHE_DIR=/out" \
  -e "MOATGATE_NATIVE_CACHE_DIR=/out/native" \
  -e "TT_METAL_INSPECTOR=0" \
  -e "PYTHONPATH=${TT_HOME_HOST}:${TT_HOME_HOST}/ttnn:/w/model:/w" \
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
POD_RC=0
wait "$POD_PID" || POD_RC=$?
POD_PID=""
exit "$POD_RC"
