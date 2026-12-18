#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CARDS="${MOATGATE_CARDS:-${TT_VISIBLE_DEVICES:-0,3,1,2}}"
PORT="${MOATGATE_BACKEND_PORT:-8091}"
TOPO="${MOATGATE_TOPOLOGY:-4card-bf4}"
if [[ -z "${Q4_QUANT:-}" ]]; then
  if [[ "$TOPO" == "4card" ]]; then
    Q4_QUANT="bf4_bf8"
  else
    Q4_QUANT="bf4"
  fi
fi
IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
CNAME="moatgate-qwen38-flash-next-${PORT}"

IFS=',' read -r -a RAW_CARDS <<< "$CARDS"
CARD_ARR=()
for c in "${RAW_CARDS[@]}"; do
  c_trim="${c// /}"
  [[ -n "$c_trim" ]] && CARD_ARR+=("$c_trim")
done
NCARDS="${#CARD_ARR[@]}"
if [[ "$NCARDS" -ne 4 ]]; then
  echo "Qwen3.8-Flash-Next requires 4 Blackhole cards (got $NCARDS in CARDS='$CARDS')" >&2
  exit 2
fi
if [[ "${Q4_QUANT}" != "bf4" && "${Q4_QUANT}" != "bf4_bf8" ]]; then
  Q4_QUANT="bf4"
fi

# Canonical closed-ring order for 4x p150a: 0-3-1-2-0
sorted_cards="$(printf '%s\n' "${CARD_ARR[@]}" | sort -n | tr '\n' ',' | sed 's/,$//')"
if [[ "$sorted_cards" == "0,1,2,3" ]]; then
  CARDS="0,3,1,2"
  CARD_ARR=(0 3 1 2)
fi

FLASH_ND=4
FLASH_MESH="1,4"
MGD="/w/flash_next/p5prep/mgd_1x4_ring_ink.textproto"
CCL_LINKS="2"
MAX_CTX="${SERVE_MAX_CTX:-auto}"
if [[ "${Q4_QUANT}" == "bf4_bf8" ]]; then
  DRAM_HEADROOM_GB="${SERVE_DRAM_HEADROOM_GB:-3.2}"
else
  DRAM_HEADROOM_GB="${SERVE_DRAM_HEADROOM_GB:-4.5}"
fi
MAX_CTX_CAP="${SERVE_MAX_CTX_CAP:-262144}"
CACHE_HOST_DIR="${QWEN38_FN_CACHE_DIR:-/mnt/nvme/qwen38-flash-next-cache}"
mkdir -p "$CACHE_HOST_DIR"

# Resolve FP8 & DFlash2 model directories from Moatgate's MOATGATE_MODEL_PATHS or server defaults.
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
    "/mnt/nvme/moatgate/data/models/hf/Qwen/Qwen3.8-Flash-Next-FP8@main" \
    "/mnt/nvme/llm-hf/qwen38-flash-next-fp8"; do
    if [[ -d "$cand" ]]; then
      FP8_DIR="$cand"
      break
    fi
  done
fi
if [[ -z "$DF2_DIR" ]]; then
  for cand in \
    "/mnt/nvme/moatgate/data/models/hf/incoai/Qwen3.8-Flash-Next-DFlash2@main" \
    "/mnt/nvme/llm-hf/qwen38-flash-next-dflash2"; do
    if [[ -d "$cand" ]]; then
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

ACQUIRED_LOCKS=()
POD_PID=""
CLEANED=0

cleanup() {
  if [[ "$CLEANED" -eq 1 ]]; then
    return
  fi
  CLEANED=1
  trap - TERM INT EXIT
  echo "Closing qwen38-flash-next container ${CNAME}..."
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
  printf 'moatgate-qwen38-flash-next cards=%s port=%s topo=%s quant=%s %s\n' "$CARDS" "$PORT" "$TOPO" "$Q4_QUANT" "$(date -Iseconds)" > "$lk/owner"
  ACQUIRED_LOCKS+=("$lk")
done

podman rm -f "$CNAME" >/dev/null 2>&1 || true

PY_INNER="
import signal, sys
sys.path.insert(0, '/w')
sys.path.insert(0, '/w/model')
import serve_openai as s

def _stop(signum, frame):
    eng = getattr(s, 'ENGINE', None)
    if eng is not None and hasattr(eng, '_job_q'):
        eng._job_q.put(None)
    else:
        raise SystemExit(0)

signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
s.main()
print('qwen38-flash-next: mesh closed', flush=True)
"

podman run --rm --name "$CNAME" --network=host \
  --ulimit memlock=-1:-1 --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v /opt/ep0/tt-metal:/opt/ep0/tt-metal:ro \
  -v /opt/ep0/topo4.py:/opt/ep0/topo4.py:ro \
  -v /opt/qwen4:/w \
  -v /opt/qwen4/flash_next:/w/model:ro \
  -v "${SCRIPT_DIR}/adapter/serve_openai.py:/w/serve_openai.py:ro" \
  -v "${CACHE_HOST_DIR}:/out" \
  -v "${DF2_DIR}:/models/df2:ro" \
  -v "${FP8_DIR}:/models/qwen4:ro" \
  -e "FLASH_MODEL=/models/qwen4" \
  -e "SERVE_MODEL_ID=qwen38-flash-next" \
  -e "SERVE_TOK_PATH=/models/qwen4/tokenizer.json" \
  -e "Q4_DF2_CFG=/models/df2/config.json" \
  -e "Q4_DF2_CKPT=/models/df2/model.safetensors" \
  -e "FLASH_ND=${FLASH_ND}" \
  -e "FLASH_MESH=${FLASH_MESH}" \
  -e "FLASH_MGD=${MGD}" \
  -e "PFL_CCL_LINKS=${CCL_LINKS}" \
  -e "Q4_DF2_CCL_LINKS=${CCL_LINKS}" \
  -e "Q4_DF2_VER_TOPK=${Q4_DF2_VER_TOPK:-32}" \
  -e "Q4_LONG_IDX_SP2=${Q4_LONG_IDX_SP2:-0}" \
  -e "Q4_QUANT=${Q4_QUANT}" \
  -e "Q4_PRESET=off" \
  -e "PFL_MOECOMB_BLK=${PFL_MOECOMB_BLK:-16}" \
  -e "Q4_SH9=${Q4_SH9:-1}" \
  -e "Q4_EMMV_BU_U=${Q4_EMMV_BU_U:-8}" \
  -e "TT_LOGGER_LEVEL=Error" \
  -e "TT_METAL_HOME=/opt/ep0/tt-metal" \
  -e "TT_METAL_CACHE=/out/ttjit_q38fn_${CARDS//,/_}" \
  -e "TT_METAL_LOGS_PATH=/out/ttlogs_q38fn_${PORT}" \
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
  -e "Q4_PAGED_LONG=${Q4_PAGED_LONG:-1}" \
  -e "Q4_PREFIX_CACHE=${Q4_PREFIX_CACHE:-1}" \
  -e "Q4_PREFIX_MAX_GDN_CKPTS=${Q4_PREFIX_MAX_GDN_CKPTS:-64}" \
  -e "Q4_PREFIX_MAX_PAGES=${Q4_PREFIX_MAX_PAGES:-0}" \
  -e "Q4_PREFIX_CKPT_STRIDE=${Q4_PREFIX_CKPT_STRIDE:-0}" \
  -e "SERVE_PY_INNER=${PY_INNER}" \
  -w /w --user root --entrypoint bash "$IMG" -c \
  "unset LD_LIBRARY_PATH; source /home/container_app_user/tt-metal/python_env/bin/activate; exec python3 -u -c \"\$SERVE_PY_INNER\"" &

POD_PID=$!
wait "$POD_PID"
POD_PID=""
