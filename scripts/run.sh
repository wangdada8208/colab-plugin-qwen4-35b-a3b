#!/usr/bin/env bash
# Colab Playground worker for Qwen4-35B-A3B on an L4 runtime (Swift-Heretic + PolyStrata poly.16 default, llama.cpp dual-engine).
set -euo pipefail

QWEN4_RUN_VERSION="0.7.0"
RUN_DIR="${PLUGIN_RUN_DIR:-/tmp/qwen4-plugin-run}"
STATUS_FILE="${PLUGIN_STATUS_FILE:-$RUN_DIR/status.json}"
HEARTBEAT_FILE="${PLUGIN_HEARTBEAT:-$RUN_DIR/heartbeat}"
DRIVE_DIR="${PLUGIN_DRIVE_DIR:-}"
if [ -n "${PLUGIN_HF_TOKEN:-}" ]; then
  export HF_TOKEN="$PLUGIN_HF_TOKEN"
fi
CACHE_SUBDIR="${PLUGIN_INPUT_CACHE_DIR:-Qwen4-35B-A3B-Cache}"
CACHE_SUBDIR="${CACHE_SUBDIR#/}"
CACHE_SUBDIR="${CACHE_SUBDIR%/}"
[ -z "$CACHE_SUBDIR" ] && CACHE_SUBDIR="Qwen4-35B-A3B-Cache"
case "$CACHE_SUBDIR" in
  *..*) echo "cache_dir must not contain '..'"; exit 2 ;;
esac

MODEL_VARIANT="${PLUGIN_INPUT_MODEL_VARIANT:-swift-heretic}"
case "$MODEL_VARIANT" in
  swift-heretic|heretic-v3|sc117|official) ;;
  *) echo "model_variant must be swift-heretic, heretic-v3, sc117, or official (got: $MODEL_VARIANT)"; exit 2 ;;
esac
ENGINE="${PLUGIN_INPUT_ENGINE:-polystrata}"
case "$ENGINE" in
  polystrata|llama-cpp) ;;
  *) echo "engine must be polystrata or llama-cpp (got: $ENGINE)"; exit 2 ;;
esac
POLYSTRATA_DRAFTER="${PLUGIN_INPUT_POLYSTRATA_DRAFTER:-mtp}"
case "$POLYSTRATA_DRAFTER" in
  mtp|dflash2|none) ;;
  *) echo "polystrata_drafter must be mtp, dflash2, or none (got: $POLYSTRATA_DRAFTER)"; exit 2 ;;
esac
POLYSTRATA_FAST_DRAFT_HEAD_IN="${PLUGIN_INPUT_POLYSTRATA_FAST_DRAFT_HEAD:-0}"
POLYSTRATA_CONV_CACHE_MIB="${PLUGIN_INPUT_CONVERSATION_CACHE_MIB:-30720}"
case "$POLYSTRATA_CONV_CACHE_MIB" in
  auto|''|*[!0-9]*)
    if [ "$POLYSTRATA_CONV_CACHE_MIB" != "auto" ]; then
      echo "conversation_cache_mib must be 'auto' or a non-negative integer (got: $POLYSTRATA_CONV_CACHE_MIB)"; exit 2
    fi
    ;;
esac
POLYSTRATA_CONV_CACHE_SLOTS="${PLUGIN_INPUT_CONVERSATION_CACHE_SLOTS:-12}"
case "$POLYSTRATA_CONV_CACHE_SLOTS" in
  ''|*[!0-9]*) echo "conversation_cache_slots must be a positive integer (got: $POLYSTRATA_CONV_CACHE_SLOTS)"; exit 2 ;;
esac
POLYSTRATA_CONV_CACHE_MIN_FREE_MIB="${PLUGIN_INPUT_CONVERSATION_CACHE_MIN_FREE_MIB:-6144}"
case "$POLYSTRATA_CONV_CACHE_MIN_FREE_MIB" in
  ''|*[!0-9]*) echo "conversation_cache_min_free_mib must be a non-negative integer (got: $POLYSTRATA_CONV_CACHE_MIN_FREE_MIB)"; exit 2 ;;
esac
POLYSTRATA_PROMPT_CACHE="${PLUGIN_INPUT_PROMPT_CACHE:-16}"
case "$POLYSTRATA_PROMPT_CACHE" in
  ''|*[!0-9]*) echo "prompt_cache must be a non-negative integer (got: $POLYSTRATA_PROMPT_CACHE)"; exit 2 ;;
esac

MODEL_SOURCE="${PLUGIN_INPUT_MODEL_SOURCE:-hf-fast}"
case "$MODEL_SOURCE" in
  hf-fast|drive) ;;
  *) echo "model_source must be hf-fast or drive (got: $MODEL_SOURCE)"; exit 2 ;;
esac
VERIFY_SHA256_IN="${PLUGIN_INPUT_VERIFY_SHA256:-0}"

CONTEXT_SIZE="${PLUGIN_INPUT_CONTEXT_SIZE:-262144}"
PARALLEL="${PLUGIN_INPUT_PARALLEL:-1}"
case "$PARALLEL" in
  1|2|4) ;;
  *) echo "parallel must be 1, 2, or 4 (got: $PARALLEL)"; exit 2 ;;
esac
QUANT="${PLUGIN_INPUT_QUANT:-UD-IQ4_XS}"
MOE_MODE="${PLUGIN_INPUT_MOE_MODE:-auto}"
N_CPU_MOE="${PLUGIN_INPUT_N_CPU_MOE:-3}"
MOE_CACHE_MIB="${PLUGIN_INPUT_MOE_CACHE_MIB:-512}"
ENGRAM_QUANT="${PLUGIN_INPUT_ENGRAM_QUANT:-Q8_0}"
ENABLE_MTP_IN="${PLUGIN_INPUT_ENABLE_MTP:-0}"
ENABLE_VISION_IN="${PLUGIN_INPUT_ENABLE_VISION:-0}"
API_PORT="${PLUGIN_INPUT_API_PORT:-8000}"

bool_enabled() {
  case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" in
    ""|0|false|no|off) return 1 ;;
    *) return 0 ;;
  esac
}
if bool_enabled "$ENABLE_MTP_IN"; then ENABLE_MTP=1; else ENABLE_MTP=0; fi
if bool_enabled "$ENABLE_VISION_IN"; then ENABLE_VISION=1; else ENABLE_VISION=0; fi
if bool_enabled "$VERIFY_SHA256_IN"; then VERIFY_SHA256=1; else VERIFY_SHA256=0; fi
if bool_enabled "$POLYSTRATA_FAST_DRAFT_HEAD_IN"; then POLYSTRATA_FAST_DRAFT_HEAD=1; else POLYSTRATA_FAST_DRAFT_HEAD=0; fi
export QWEN4_VERIFY_SHA256="$VERIFY_SHA256"

# Byte-identical assets shared across all four variants (verified HTTP 200 + LFS SHA-256).
SHARED_SHARD2_REPO="unsloth/Qwen4-35B-A3B-GGUF"
SHARED_SHARD2_REL="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
SHARED_SHARD2_SIZE=11520258240
SHARED_SHARD2_SHA256="419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"

MMPROJ_REPO="unsloth/Qwen4-35B-A3B-GGUF"
DFLASH2_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"

case "${MODEL_VARIANT}:${QUANT}" in
  swift-heretic:UD-IQ4_XS)
    MODEL_REPO="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF"
    MODEL_REL="Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS-00001-of-00002.gguf"
    MODEL_SIZE=20516282464
    MODEL_SHA256="542f942e81aade39c86a9035063b9e84d1ae06787c54cf3d4f043dd0b62e3f7f"
    ;;
  swift-heretic:GSQ-RCO-IQ3_XXS)
    MODEL_REPO="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF"
    MODEL_REL="Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    MODEL_SIZE=15537914080
    MODEL_SHA256="7b318ace0c77384e85b9d38e77f10b7b2b282cba2d5dc0d67181f824b5920e08"
    ;;
  swift-heretic:GSQ-RCO-IQ3_S)
    MODEL_REPO="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF"
    MODEL_REL="Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    MODEL_SIZE=16613949664
    MODEL_SHA256="99bca265590f6f8ac4b1331099be876920d4d73b0e901417c88dd4e593e90b61"
    ;;
  swift-heretic:UD-Q4_K_XL)
    MODEL_REPO="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF"
    MODEL_REL="Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00001-of-00002.gguf"
    MODEL_SIZE=24719106144
    MODEL_SHA256="0b027aaa6adf3c015488d9199819711db9c1d7cc72dd400d848fcf10c11ac6d6"
    ;;
  heretic-v3:UD-IQ4_XS)
    MODEL_REPO="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF"
    MODEL_REL="Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-IQ4_XS-00001-of-00002.gguf"
    MODEL_SIZE=20516282464
    MODEL_SHA256="40c7bdd2fd62becb73f69e1a2b921892047deff976376091ceba6419f8064e01"
    ;;
  heretic-v3:GSQ-RCO-IQ3_XXS)
    MODEL_REPO="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF"
    MODEL_REL="Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    MODEL_SIZE=15537914144
    MODEL_SHA256="f2fdd94c127873cd47c515b8b8308128ded47bd54f48775e4516400815996891"
    ;;
  heretic-v3:GSQ-RCO-IQ3_S)
    MODEL_REPO="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF"
    MODEL_REL="Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    MODEL_SIZE=16613949728
    MODEL_SHA256="4cceb1c7df15d71fb6246a1f0330aad2e2bb323bdae1d5989252f045db42c116"
    ;;
  heretic-v3:UD-Q4_K_XL)
    MODEL_REPO="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF"
    MODEL_REL="Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf"
    MODEL_SIZE=24719106144
    MODEL_SHA256="527d0266c8b935641a1b0980345493968fd27f6e965b02260b4616108912f702"
    ;;
  sc117:UD-IQ4_XS)
    MODEL_REPO="SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"
    MODEL_REL="UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
    MODEL_SIZE=20516282464
    MODEL_SHA256="7cfc30e5159a67346061c2084cf4e65f068b2b0ad17c12f255903767acdf317f"
    ;;
  sc117:UD-Q4_K_XL)
    MODEL_REPO="SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"
    MODEL_REL="UD-Q4_K_XL/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf"
    MODEL_SIZE=24719106144
    MODEL_SHA256="a61b69570bf33ed81ba1b6c43e634df5c3c89bcb9ac954b3b2c5f81b2060eb7d"
    ;;
  official:UD-IQ4_XS)
    MODEL_REPO="unsloth/Qwen4-35B-A3B-GGUF"
    MODEL_REL="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    MODEL_SIZE=20516282464
    MODEL_SHA256="9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"
    ;;
  official:UD-Q4_K_XL)
    MODEL_REPO="unsloth/Qwen4-35B-A3B-GGUF"
    MODEL_REL="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    MODEL_SIZE=24719106144
    MODEL_SHA256="df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"
    ;;
  *)
    echo "Unsupported (model_variant, quant) combination: ($MODEL_VARIANT, $QUANT). Supported: swift-heretic/heretic-v3 support UD-IQ4_XS, GSQ-RCO-IQ3_XXS, GSQ-RCO-IQ3_S, UD-Q4_K_XL; sc117/official support UD-IQ4_XS, UD-Q4_K_XL. 不支持的变体与量化组合，请检查 model_variant 与 quant。"
    exit 2
    ;;
esac
export QWEN4_MODEL_REPO="$MODEL_REPO"
SHARD2_REL="${MODEL_REL%-00001-of-00002.gguf}-00002-of-00002.gguf"
SHARD2_SIZE="$SHARED_SHARD2_SIZE"
SHARD2_SHA256="$SHARED_SHARD2_SHA256"
ENGRAM_REPO="unsloth/Qwen4-35B-A3B-GGUF"
ENGRAM_REL="engram/Qwen4-35B-A3B-engram-${ENGRAM_QUANT}.gguf_file"
MMPROJ_REL="mmproj-BF16.gguf"
DFLASH2_CFG_REL="drafters/qwen4-dflash2/config.json"
DFLASH2_WEIGHTS_REL="drafters/qwen4-dflash2/model.safetensors"
ALIAS="Qwen4-35B-A3B"

ENGRAM_Q8_SIZE=21760487616
ENGRAM_IQ4_SIZE=11520258240
MMPROJ_SIZE=902822144
DFLASH2_CFG_SIZE=2072
DFLASH2_WEIGHTS_SIZE=790326352
ENGRAM_Q8_SHA256="0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec"
ENGRAM_IQ4_SHA256="da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b"
MMPROJ_SHA256="db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"
DFLASH2_CFG_SHA256="62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"
DFLASH2_WEIGHTS_SHA256="50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"

LOCAL_ROOT="${QWEN4_LOCAL_ROOT:-/content/qwen4-cache}"
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-/content/llama-bin}"
LLAMA_SERVER="$LLAMA_BIN_DIR/bin/llama-server"
ARCHIVE_NAME="llama-server-l4-sm89.tar.zst"
POLY_ROOT="${POLY_ROOT:-/content/polystrata}"
POLY_BIN_DIR="${POLY_BIN_DIR:-$POLY_ROOT/engine-poly}"
POLY_PACK_DIR="${POLY_PACK_DIR:-$POLY_ROOT/pack}"
POLY_REPO_DIR="${POLY_REPO_DIR:-/content/polystrata-repo}"
POLY_REPO_URL="${POLY_REPO_URL:-https://github.com/simplexai-labs/PolyStrata}"
POLY_REPO_TAG="${POLY_REPO_TAG:-v0.2.20-poly.16}"
POLY_ARCHIVE_NAME="strata-poly-linux-x64-cuda13-5b8b827ef8390f97.tar.gz"
POLY_RELEASE_URL="${POLY_RELEASE_URL:-https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20-poly.16/strata-poly-linux-x64-cuda13-5b8b827ef8390f97.tar.gz}"
POLY_ARCHIVE_SIZE="${POLY_ARCHIVE_SIZE:-152430133}"
POLY_ARCHIVE_SHA256="${POLY_ARCHIVE_SHA256:-bbf278341a361c2d1399981ae3252365093c50b4821887df05f1066b27eb4404}"
POLY_CFG_FILE="$RUN_DIR/strata-qwen4.json"
POLY_ENGINE_LOG="$RUN_DIR/strata-engine.log"
SERVER_LOG="$RUN_DIR/server.log"

mkdir -p "$RUN_DIR"
API_KEY_INPUT="${PLUGIN_INPUT_API_KEY:-}"
API_KEY=""
API_KEY_SOURCE="unresolved"
API_KEY_PERSISTED=0
HB_PID=""
SERVER_PID=""
TUNNEL_PID=""
PREWARM_PID=""
TUNNEL_LOG="$RUN_DIR/cloudflared.log"
PUBLIC_URL=""
PUBLIC_API_BASE=""
TUNNEL_MODE="quick-tunnel"
NAMED_TUNNEL_ENABLED=0
NAMED_TUNNEL_URL=""
CF_TOKEN_FILE="$RUN_DIR/cf-tunnel-token"
CURRENT_STAGE="check"
CACHE_MODE="unknown"
DRIVE_CONNECTED=0
BUILD_MODE="unknown"
CLOUDFLARED_SOURCE="unknown"
GPU_NAME="unknown"
GPU_MEM_MIB="0"
GPU_USED="0"
MEM_LINE="unknown"
TPS="0"
NCTX_SLOT="$CONTEXT_SIZE"
STOPPING=0
TUNNEL_BACKOFF=15
TUNNEL_RETRY_AFTER=0
TUNNEL_RECONNECTING=0
TUNNEL_SELF_VERIFIED=0
FINAL_MOE_MODE="$MOE_MODE"
FINAL_N_CPU_MOE="$N_CPU_MOE"
FINAL_MOE_CACHE_MIB="$MOE_CACHE_MIB"
ENGRAM_PREWARM_STATUS="not-started"
PROC_MEMINFO_PATH="${PROC_MEMINFO_PATH:-/proc/meminfo}"
COLAB_JUPYTER_KEEPALIVE_URL="${COLAB_JUPYTER_KEEPALIVE_URL:-http://127.0.0.1:8080/api/sessions}"
JUPYTER_KEEPALIVE_INTERVAL="${JUPYTER_KEEPALIVE_INTERVAL:-45}"
LAST_JUPYTER_KEEPALIVE=0

write_status() {
  local state="$1"
  local stage="$2"
  local progress="$3"
  local message="$4"
  local outputs_json="${5-}"
  [ -n "$outputs_json" ] || outputs_json='{}'
  CURRENT_STAGE="$stage"
  STATUS_OUTPUTS_JSON="$outputs_json" python3 - "$STATUS_FILE" "$state" "$stage" "$progress" "$message" <<'PY'
import json, os, sys
path, state, stage, progress_s, message = sys.argv[1:6]
outputs_s = os.environ.get("STATUS_OUTPUTS_JSON", "{}")
data = {"state": state, "stage": stage, "message": message}
if progress_s != "":
    try:
        data["progress"] = max(0.0, min(1.0, float(progress_s)))
    except ValueError:
        pass
if outputs_s and outputs_s != "{}":
    try:
        obj = json.loads(outputs_s)
        if isinstance(obj, dict) and obj:
            data["outputs"] = obj
    except Exception:
        pass
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
os.replace(tmp, path)
PY
}

fail() {
  local msg="$1"
  echo "[ERROR] $msg"
  stop_heartbeat_loop
  write_status "failed" "$CURRENT_STAGE" "" "$msg"
  exit 1
}

touch_heartbeat() {
  date -u +%s > "$HEARTBEAT_FILE" 2>/dev/null || touch "$HEARTBEAT_FILE" 2>/dev/null || true
}

start_heartbeat_loop() {
  touch_heartbeat
  (
    while true; do
      sleep 20
      touch_heartbeat
    done
  ) &
  HB_PID=$!
}

stop_heartbeat_loop() {
  if [ -n "${HB_PID:-}" ] && kill -0 "$HB_PID" 2>/dev/null; then
    kill "$HB_PID" 2>/dev/null || true
    wait "$HB_PID" 2>/dev/null || true
  fi
  HB_PID=""
}

cleanup() {
  if [ "$STOPPING" = "1" ]; then
    return
  fi
  STOPPING=1
  stop_heartbeat_loop
  if [ -n "${PREWARM_PID:-}" ] && kill -0 "$PREWARM_PID" 2>/dev/null; then
    kill "$PREWARM_PID" 2>/dev/null || true
    wait "$PREWARM_PID" 2>/dev/null || true
  fi
  PREWARM_PID=""
  if [ -n "${TUNNEL_PID:-}" ] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
  fi
  rm -f "$CF_TOKEN_FILE" "$CF_TOKEN_FILE.tmp" 2>/dev/null || true
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
}

on_signal() {
  echo "[SIGNAL] Shutting down Qwen4 server..."
  cleanup
  exit 0
}
if [ "${QWEN4_SOURCE_ONLY:-0}" != "1" ]; then
  trap on_signal SIGTERM SIGINT
  trap cleanup EXIT

  start_heartbeat_loop
fi

expected_size_for() {
  case "$1" in
    "$MODEL_REL") echo "$MODEL_SIZE" ;;
    "$SHARED_SHARD2_REL"|"$SHARD2_REL") echo "$SHARED_SHARD2_SIZE" ;;
    engram/*Q8_0.gguf_file) echo "$ENGRAM_Q8_SIZE" ;;
    engram/*IQ4_NL.gguf_file) echo "$ENGRAM_IQ4_SIZE" ;;
    "$MMPROJ_REL") echo "$MMPROJ_SIZE" ;;
    "$DFLASH2_CFG_REL") echo "$DFLASH2_CFG_SIZE" ;;
    "$DFLASH2_WEIGHTS_REL") echo "$DFLASH2_WEIGHTS_SIZE" ;;
    *) echo "0" ;;
  esac
}

expected_sha_for() {
  case "$1" in
    "$MODEL_REL") echo "$MODEL_SHA256" ;;
    "$SHARED_SHARD2_REL"|"$SHARD2_REL") echo "$SHARED_SHARD2_SHA256" ;;
    engram/*Q8_0.gguf_file) echo "$ENGRAM_Q8_SHA256" ;;
    engram/*IQ4_NL.gguf_file) echo "$ENGRAM_IQ4_SHA256" ;;
    "$MMPROJ_REL") echo "$MMPROJ_SHA256" ;;
    "$DFLASH2_CFG_REL") echo "$DFLASH2_CFG_SHA256" ;;
    "$DFLASH2_WEIGHTS_REL") echo "$DFLASH2_WEIGHTS_SHA256" ;;
    *) echo "" ;;
  esac
}

expected_repo_for() {
  case "$1" in
    "$DFLASH2_CFG_REL"|"$DFLASH2_WEIGHTS_REL") echo "$DFLASH2_REPO" ;;
    "$SHARED_SHARD2_REL") echo "$SHARED_SHARD2_REPO" ;;
    "$MMPROJ_REL") echo "$MMPROJ_REPO" ;;
    engram/*) echo "$ENGRAM_REPO" ;;
    *) echo "$MODEL_REPO" ;;
  esac
}

expected_hf_rel_for() {
  case "$1" in
    "$DFLASH2_CFG_REL") echo "config.json" ;;
    "$DFLASH2_WEIGHTS_REL") echo "model.safetensors" ;;
    *) echo "$1" ;;
  esac
}

required_rels() {
  printf '%s\n' "$MODEL_REL"
  if [ "$ENGINE" = "polystrata" ]; then
    # Shared single physical copy of the byte-identical 10.73 GiB IQ4_NL shard-2 across all variants.
    printf '%s\n' "$SHARED_SHARD2_REL"
    if [ "$POLYSTRATA_DRAFTER" = "dflash2" ]; then
      printf '%s\n' "$DFLASH2_CFG_REL" "$DFLASH2_WEIGHTS_REL"
    fi
  else
    printf '%s\n' "$ENGRAM_REL"
  fi
  if [ "$ENABLE_VISION" = "1" ]; then
    printf '%s\n' "$MMPROJ_REL"
  fi
}

ensure_polystrata_shard2_link() {
  local root="${1:-$LOCAL_ROOT}"
  [ "$ENGINE" = "polystrata" ] || return 0
  [ "$SHARD2_REL" = "$SHARED_SHARD2_REL" ] && return 0
  local target="$root/$SHARED_SHARD2_REL"
  local link="$root/$SHARD2_REL"
  if [ ! -f "$target" ] || [ "$(file_size "$target")" != "$SHARED_SHARD2_SIZE" ]; then
    echo "[restore] error: shared shard-2 missing or wrong size: $target" >&2
    return 1
  fi
  if [ -e "$link" ] && [ "$link" -ef "$target" ]; then
    return 0
  fi
  if [ -f "$link" ] && [ ! -L "$link" ] && [ "$(file_size "$link")" = "$SHARED_SHARD2_SIZE" ]; then
    return 0
  fi
  rm -f "$link"
  mkdir -p "$(dirname "$link")"
  if ln "$target" "$link" 2>/dev/null; then
    echo "[restore] Hardlinked shared shard-2: $SHARD2_REL -> $SHARED_SHARD2_REL"
  else
    local rel_target
    rel_target=$(python3 -c 'import os, sys; print(os.path.relpath(sys.argv[1], os.path.dirname(sys.argv[2])))' "$target" "$link")
    ln -s "$rel_target" "$link"
    echo "[restore] Symlinked shared shard-2: $SHARD2_REL -> $rel_target"
  fi
  [ -r "$link" ] && [ "$(file_size "$link")" = "$SHARED_SHARD2_SIZE" ]
}

file_size() {
  stat -c '%s' "$1" 2>/dev/null || echo 0
}

sha256_of_file() {
  sha256sum "$1" 2>/dev/null | awk '{print $1}'
}

file_matches_expected() {
  local root="$1"
  local rel="$2"
  local path="$root/$rel"
  local want got sha digest
  want="$(expected_size_for "$rel")"
  got="$(file_size "$path")"
  if [ ! -f "$path" ] || [ "$got" != "$want" ]; then
    return 1
  fi
  if [ "$VERIFY_SHA256" = "1" ]; then
    sha="$(expected_sha_for "$rel")"
    if [ -n "$sha" ]; then
      digest="$(sha256_of_file "$path")"
      [ "$digest" = "$sha" ] || return 1
    fi
  fi
  return 0
}

files_ready_in() {
  local root="$1"
  local rel
  while IFS= read -r rel; do
    if ! file_matches_expected "$root" "$rel"; then
      return 1
    fi
  done < <(required_rels)
  return 0
}

write_cache_tool() {
  cat > "$RUN_DIR/cache_tool.py" <<'PY'
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse

try:
    CHUNK = max(1, min(64, int(os.environ.get("QWEN4_COPY_CHUNK_MIB", "8")))) * 1024 * 1024
except ValueError:
    CHUNK = 8 * 1024 * 1024


def truthy(value):
    return str(value or "").strip().lower() not in ("", "0", "false", "no", "off")


def fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_progress(path, done, total, rel):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"done_bytes": done, "total_bytes": total, "current_rel": rel, "ts": time.time()}, f)
    os.replace(tmp, path)


class Progress:
    def __init__(self, path, total):
        self.path = path
        self.total = total
        self.lock = threading.Lock()
        self.completed = 0
        self.active = {}
        self.current_rel = "preparing"

    def _write_locked(self):
        done = self.completed + sum(self.active.values())
        write_progress(self.path, done, self.total, self.current_rel)

    def update(self, rel, done):
        with self.lock:
            self.active[rel] = done
            self.current_rel = rel
            self._write_locked()

    def discard(self, rel):
        with self.lock:
            self.active.pop(rel, None)
            self._write_locked()

    def finish(self, rel, size):
        with self.lock:
            self.active.pop(rel, None)
            self.completed += size
            self.current_rel = rel
            self._write_locked()


def sha256_file(path):
    h = hashlib.sha256()
    buf = bytearray(CHUNK)
    view = memoryview(buf)
    with open(path, "rb") as f:
        while True:
            n = f.readinto(buf)
            if not n:
                break
            h.update(view[:n])
    return h.hexdigest()


def file_ok(path, size, sha, verify=False):
    try:
        if not os.path.isfile(path) or os.path.getsize(path) != int(size):
            return False
    except OSError:
        return False
    if truthy(verify) and sha:
        return sha256_file(path) == sha
    return True


def copy_verified_stream(src, dst, size, sha, progress, rel, verify=False):
    tmp = dst + ".tmp"
    h = hashlib.sha256() if truthy(verify) else None
    copied = 0
    buf = bytearray(CHUNK)
    view = memoryview(buf)
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            while True:
                n = fin.readinto(buf)
                if not n:
                    break
                chunk = view[:n]
                fout.write(chunk)
                if h is not None:
                    h.update(chunk)
                copied += n
                if copied > size:
                    raise RuntimeError(f"source grew beyond expected size for {rel}: {copied} > {size}")
                if copied % (64 * 1024 * 1024) < CHUNK:
                    progress.update(rel, copied)
            fout.flush()
            os.fsync(fout.fileno())
        if copied != size:
            raise RuntimeError(f"size mismatch for {rel}: got {copied}, want {size}")
        if h is not None and sha and h.hexdigest() != sha:
            raise RuntimeError(f"sha256 mismatch for {rel}: got {h.hexdigest()}, want {sha}")
        os.replace(tmp, dst)
        fsync_dir(os.path.dirname(dst))
    except Exception:
        progress.discard(rel)
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def copy_one(job, src_root, dst_root, progress, verify=False):
    rel, size, sha = job["rel"], int(job["size"]), job.get("sha256") or ""
    src = os.path.join(src_root, rel)
    dst = os.path.join(dst_root, rel)
    if file_ok(dst, size, sha, verify):
        progress.finish(rel, size)
        return {"rel": rel, "bytes": size, "reused": True}
    if os.path.lexists(dst):
        os.remove(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    progress.update(rel, 0)
    copy_verified_stream(src, dst, size, sha, progress, rel, verify)
    progress.finish(rel, size)
    return {"rel": rel, "bytes": size, "reused": False}


def copy_jobs(jobs_path, src_root, dst_root, progress_path, verify_value=None):
    with open(jobs_path, encoding="utf-8") as f:
        jobs = json.load(f)
    verify = truthy(verify_value if verify_value is not None else os.environ.get("QWEN4_VERIFY_SHA256", "0"))
    try:
        workers = int(os.environ.get("QWEN4_COPY_WORKERS", "2"))
    except ValueError:
        workers = 2
    workers = max(1, min(8, workers))
    total = sum(int(j["size"]) for j in jobs)
    progress = Progress(progress_path, total)
    if not jobs:
        print(json.dumps({"ok": True, "bytes": 0, "workers": workers, "verify_sha256": verify}, sort_keys=True))
        return

    results = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = {pool.submit(copy_one, job, src_root, dst_root, progress, verify): job for job in jobs}
        for fut in concurrent.futures.as_completed(futures):
            job = futures[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append(f"{job.get('rel', '<unknown>')}: {exc}")
    if errors:
        raise SystemExit("copy failed: " + "; ".join(errors))
    print(json.dumps({
        "ok": True,
        "bytes": total,
        "workers": workers,
        "verify_sha256": verify,
        "reused": sum(1 for r in results if r.get("reused")),
    }, sort_keys=True))


def configure_hf_mode(mode):
    if mode == "single":
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        os.environ["HF_HUB_DISABLE_XET"] = "1"
    elif mode == "normal":
        os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
        os.environ.pop("HF_HUB_DISABLE_XET", None)


def download(repo, root, jobs_path, verify_value=None, mode="normal"):
    verify = truthy(verify_value if verify_value is not None else os.environ.get("QWEN4_VERIFY_SHA256", "0"))
    configure_hf_mode(mode)
    from huggingface_hub import hf_hub_download
    with open(jobs_path, encoding="utf-8") as f:
        jobs = json.load(f)
    for job in jobs:
        rel, size, sha = job["rel"], int(job["size"]), job.get("sha256") or ""
        job_repo = job.get("repo") or repo
        hf_rel = job.get("hf_rel") or rel
        dest = os.path.join(root, rel)
        if file_ok(dest, size, sha, verify):
            print(f"already complete: {rel}", flush=True)
            continue
        if os.path.lexists(dest):
            os.remove(dest)
        print(f"downloading ({mode}): {rel}", flush=True)
        if hf_rel == rel:
            path = hf_hub_download(repo_id=job_repo, filename=hf_rel, local_dir=root)
        else:
            stage_dir = os.path.join(root, ".hf-hub-stage")
            os.makedirs(stage_dir, exist_ok=True)
            got = hf_hub_download(repo_id=job_repo, filename=hf_rel, local_dir=stage_dir)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            os.replace(got, dest)
            path = dest
        if os.path.getsize(path) != size:
            raise SystemExit(f"downloaded size mismatch for {rel}: {os.path.getsize(path)} != {size}")
        if verify and sha:
            digest = sha256_file(path)
            if digest != sha:
                raise SystemExit(f"downloaded sha256 mismatch for {rel}: {digest} != {sha}")
            print(f"verified: {rel} sha256={digest}", flush=True)
        else:
            print(f"verified exact bytes: {rel} size={size}", flush=True)
    print(json.dumps({"ok": True, "mode": mode, "verify_sha256": verify}, sort_keys=True))


def write_aria2_conf(path):
    token = os.environ.get("HF_TOKEN") or os.environ.get("PLUGIN_HF_TOKEN") or ""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.chmod(tmp, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write("# Temporary aria2 configuration; mode 0600. Never logged or passed in argv.\n")
        if token:
            if any(ch.isspace() for ch in token):
                raise SystemExit("HF_TOKEN must not contain whitespace")
            f.write("header=Authorization: Bearer " + token + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def stage_dir_for(stage_root, idx, rel):
    safe = rel.replace("/", "__").replace("\\", "__")
    return os.path.join(stage_root, "downloads", f"{idx:02d}-{safe}")


def staged_file_ok(path, size, sha, verify):
    return file_ok(path, size, sha, verify)


def finalize_staged(staged, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.replace(staged, dst)
    fsync_dir(os.path.dirname(dst))
    try:
        os.remove(staged + ".aria2")
    except OSError:
        pass
    try:
        os.rmdir(os.path.dirname(staged))
    except OSError:
        pass


def cleanup_bad_staged(staged):
    for path in (staged, staged + ".aria2"):
        try:
            os.remove(path)
        except OSError:
            pass


def aria2_download(repo, root, jobs_path, stage_root, verify_value=None):
    verify = truthy(verify_value if verify_value is not None else os.environ.get("QWEN4_VERIFY_SHA256", "0"))
    with open(jobs_path, encoding="utf-8") as f:
        jobs = json.load(f)
    total = sum(int(j["size"]) for j in jobs)
    os.makedirs(os.path.join(stage_root, "logs"), exist_ok=True)
    os.makedirs(os.path.join(stage_root, "downloads"), exist_ok=True)

    queue = []
    completed = []
    for idx, job in enumerate(jobs):
        rel, size, sha = job["rel"], int(job["size"]), job.get("sha256") or ""
        dst = os.path.join(root, rel)
        if file_ok(dst, size, sha, verify):
            print(f"reusing complete local file: {rel}", flush=True)
            completed.append(rel)
            continue
        if os.path.lexists(dst):
            os.remove(dst)
        sdir = stage_dir_for(stage_root, idx, rel)
        staged = os.path.join(sdir, os.path.basename(rel))
        if os.path.exists(staged) and os.path.getsize(staged) == size:
            if staged_file_ok(staged, size, sha, verify):
                finalize_staged(staged, dst)
                print(f"recovered completed staged file: {rel}", flush=True)
                completed.append(rel)
                continue
            cleanup_bad_staged(staged)
        elif os.path.exists(staged) and os.path.getsize(staged) > size:
            cleanup_bad_staged(staged)
        queue.append({
            "idx": idx,
            "rel": rel,
            "hf_rel": job.get("hf_rel") or rel,
            "repo": job.get("repo") or repo,
            "size": size,
            "sha256": sha,
            "dst": dst,
            "sdir": sdir,
            "staged": staged,
        })

    if not queue:
        print(json.dumps({"ok": True, "bytes": total, "verify_sha256": verify, "workers": 2, "downloaded": 0}, sort_keys=True), flush=True)
        return 0

    conf_path = os.path.join(stage_root, "aria2.conf")
    write_aria2_conf(conf_path)
    base_url = os.environ.get("QWEN4_HF_BASE_URL", "https://huggingface.co").rstrip("/")
    max_parallel = 2
    running = []
    failures = []
    started = 0

    def start_one(item):
        os.makedirs(item["sdir"], exist_ok=True)
        quoted_rel = urllib.parse.quote(item["hf_rel"], safe="/")
        url = f"{base_url}/{item['repo']}/resolve/main/{quoted_rel}?download=true"
        log_path = os.path.join(stage_root, "logs", f"{item['idx']:02d}-" + os.path.basename(item["rel"]) + ".log")
        cmd = [
            "aria2c",
            "--conf-path=" + conf_path,
            "--dir=" + item["sdir"],
            "--out=" + os.path.basename(item["rel"]),
            "-x", "16",
            "-s", "16",
            "-k", "16M",
            "--min-split-size=16M",
            "--file-allocation=none",
            "--continue=true",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "--max-tries=5",
            "--retry-wait=3",
            "--connect-timeout=15",
            "--timeout=60",
            "--summary-interval=5",
            url,
        ]
        try:
            logf = open(log_path, "ab")
            try:
                proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            finally:
                logf.close()
        except Exception as exc:
            return {"item": item, "proc": None, "start_error": str(exc), "log_path": log_path}
        print(f"aria2c started ({len(running) + 1}/{max_parallel} parallel): {item['rel']}", flush=True)
        return {"item": item, "proc": proc, "start_error": "", "log_path": log_path}

    while queue or running:
        while queue and len(running) < max_parallel:
            item = queue.pop(0)
            entry = start_one(item)
            started += 1
            if entry["proc"] is None:
                failures.append({"rel": item["rel"], "error": "aria2c failed to start: " + entry["start_error"]})
            else:
                running.append(entry)
        if not running:
            break
        time.sleep(0.2)
        for entry in list(running):
            proc = entry["proc"]
            rc = proc.poll()
            if rc is None:
                continue
            running.remove(entry)
            item = entry["item"]
            if staged_file_ok(item["staged"], item["size"], item["sha256"], verify):
                try:
                    finalize_staged(item["staged"], item["dst"])
                    completed.append(item["rel"])
                    print(f"downloaded and atomically installed: {item['rel']}", flush=True)
                    continue
                except Exception as exc:
                    failures.append({"rel": item["rel"], "error": f"atomic install failed: {exc}"})
                    continue
            detail = f"aria2c exit {rc}; see {entry['log_path']}"
            if os.path.exists(item["staged"]):
                detail += f"; staged bytes {os.path.getsize(item['staged'])}/{item['size']}"
            failures.append({"rel": item["rel"], "error": detail})

    if failures:
        print(json.dumps({"ok": False, "bytes": total, "verify_sha256": verify, "workers": max_parallel, "failures": failures}, sort_keys=True), flush=True)
        return 1
    print(json.dumps({"ok": True, "bytes": total, "verify_sha256": verify, "workers": max_parallel, "downloaded": started}, sort_keys=True), flush=True)
    return 0


def manifest(root, jobs_path, out_path, extra_json, verify_value=None):
    with open(jobs_path, encoding="utf-8") as f:
        jobs = json.load(f)
    files = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, encoding="utf-8") as f:
                old = json.load(f)
            if isinstance(old.get("files"), dict):
                files.update(old["files"])
        except Exception:
            pass
    verify = truthy(verify_value if verify_value is not None else os.environ.get("QWEN4_VERIFY_SHA256", "0"))
    for job in jobs:
        rel = job["rel"]
        p = os.path.join(root, rel)
        expected_sha = job.get("sha256") or ""
        digest = sha256_file(p) if verify or not expected_sha else expected_sha
        entry = {"size": os.path.getsize(p), "sha256": digest}
        if job.get("repo"):
            entry["repo"] = job["repo"]
        files[rel] = entry
    extra = {}
    if extra_json and os.path.exists(extra_json):
        with open(extra_json, encoding="utf-8") as f:
            extra = json.load(f)
    doc = {
        "schema": 1,
        "created_by": "colab-plugin-qwen4-35b-a3b",
        "model_repo": os.environ.get("QWEN4_MODEL_REPO", "unsloth/Qwen4-35B-A3B-GGUF"),
        "files": files,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    doc.update(extra)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)
    fsync_dir(os.path.dirname(out_path))
    print(json.dumps({"ok": True, "manifest": out_path}, sort_keys=True))


def atomic_copy(src, dst, mode_text=""):
    mode = int(mode_text, 8) if mode_text else None
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    buf = bytearray(CHUNK)
    view = memoryview(buf)
    try:
        open_mode = mode if mode is not None else 0o600
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, open_mode)
        with os.fdopen(fd, "wb") as fout, open(src, "rb") as fin:
            while True:
                n = fin.readinto(buf)
                if not n:
                    break
                fout.write(view[:n])
            fout.flush()
            os.fsync(fout.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, dst)
        if mode is not None:
            os.chmod(dst, mode)
        fsync_dir(os.path.dirname(dst))
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "copy":
        copy_jobs(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6] if len(sys.argv) > 6 else None)
    elif cmd == "download":
        download(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None, sys.argv[6] if len(sys.argv) > 6 else "normal")
    elif cmd == "hf-fast":
        raise SystemExit(aria2_download(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6] if len(sys.argv) > 6 else None))
    elif cmd == "manifest":
        manifest(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "", sys.argv[6] if len(sys.argv) > 6 else None)
    elif cmd == "atomic-copy":
        atomic_copy(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")
    else:
        raise SystemExit(f"unknown command: {cmd}")
PY
}

atomic_copy_file() {
  write_cache_tool
  python3 "$RUN_DIR/cache_tool.py" atomic-copy "$1" "$2" "${3:-}"
}

write_jobs_json() {
  python3 -c 'import json, sys
out = sys.argv[1]
jobs = []
for line in sys.stdin:
    line = line.rstrip("\n")
    if not line:
        continue
    parts = line.split("\t")
    rel, size, sha = parts[0], parts[1], parts[2]
    job = {"rel": rel, "size": int(size), "sha256": sha}
    if len(parts) > 3 and parts[3]:
        job["repo"] = parts[3]
    if len(parts) > 4 and parts[4]:
        job["hf_rel"] = parts[4]
    jobs.append(job)
with open(out, "w", encoding="utf-8") as f:
    json.dump(jobs, f, indent=2)' "$RUN_DIR/jobs.json"
}

prepare_jobs_json() {
  local rel sha size repo hf_rel
  {
    while IFS= read -r rel; do
      size="$(expected_size_for "$rel")"
      sha="$(expected_sha_for "$rel")"
      repo="$(expected_repo_for "$rel")"
      hf_rel="$(expected_hf_rel_for "$rel")"
      printf '%s\t%s\t%s\t%s\t%s\n' "$rel" "$size" "$sha" "$repo" "$hf_rel"
    done < <(required_rels)
  } | write_jobs_json
}

valid_api_key() {
  QWEN4_KEY_CANDIDATE="$1" python3 - <<'PY'
import os, sys
key = os.environ.get("QWEN4_KEY_CANDIDATE", "")
ok = bool(key) and key[0] != "#" and all(33 <= ord(c) <= 126 for c in key)
sys.exit(0 if ok else 1)
PY
}

generate_api_key() {
  python3 -c 'import secrets; print("sk-qwen4-" + secrets.token_hex(18))'
}

write_api_key_to_drive() {
  [ -n "${CACHE_DIR:-}" ] || return 1
  QWEN4_API_KEY_VALUE="$API_KEY" python3 - "$CACHE_DIR/.api_key" <<'PY'
import os, sys
path = sys.argv[1]
key = os.environ.get("QWEN4_API_KEY_VALUE", "")
if not key or key[0] == "#" or not all(33 <= ord(c) <= 126 for c in key):
    raise SystemExit("invalid API key for Drive persistence")
os.makedirs(os.path.dirname(path), exist_ok=True)
tmp = path + ".tmp"
try:
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key.encode("ascii"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    os.chmod(path, 0o600)
    try:
        dfd = os.open(os.path.dirname(path), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
except Exception:
    try:
        os.unlink(tmp)
    except OSError:
        pass
    raise
PY
}

write_runtime_api_key_file() {
  printf '%s' "$API_KEY" > "$RUN_DIR/api-key.tmp"
  chmod 600 "$RUN_DIR/api-key.tmp" 2>/dev/null || true
  mv -f "$RUN_DIR/api-key.tmp" "$RUN_DIR/api-key"
}

resolve_api_key() {
  API_KEY=""
  API_KEY_PERSISTED=0
  if [ -n "$API_KEY_INPUT" ]; then
    if ! valid_api_key "$API_KEY_INPUT"; then
      fail "api_key must be one line of printable ASCII without whitespace, and must not start with '#'."
    fi
    API_KEY="$API_KEY_INPUT"
    API_KEY_SOURCE="user-input"
    if [ -n "$CACHE_DIR" ]; then
      if write_api_key_to_drive; then
        API_KEY_PERSISTED=1
        echo "[check] API key saved atomically in the Drive cache for future runs."
      else
        echo "[check] warning: could not save the API key in the Drive cache; using the typed key for this run only."
      fi
    fi
  else
    local saved_key=""
    if [ -n "$CACHE_DIR" ] && [ -f "$CACHE_DIR/.api_key" ]; then
      saved_key=$(cat "$CACHE_DIR/.api_key" 2>/dev/null || true)
      if [ -n "$saved_key" ] && valid_api_key "$saved_key"; then
        API_KEY="$saved_key"
        API_KEY_SOURCE="drive-saved"
        API_KEY_PERSISTED=1
        echo "[check] Reusing the API key saved in the Drive cache."
      else
        echo "[check] warning: ignoring invalid Drive cache .api_key; generating a replacement."
      fi
    fi
    if [ -z "$API_KEY" ]; then
      API_KEY=$(generate_api_key)
      if [ -n "$CACHE_DIR" ] && write_api_key_to_drive; then
        API_KEY_SOURCE="generated-and-saved"
        API_KEY_PERSISTED=1
        echo "[check] Generated an API key and saved it atomically in the Drive cache."
      else
        API_KEY_SOURCE="generated-ephemeral"
        echo "[check] Generated an ephemeral API key for this run."
      fi
    fi
  fi
  write_runtime_api_key_file
}

copy_tree_verified() {
  local src_root="$1"
  local dst_root="$2"
  local label="$3"
  local jobs_file="${4:-$RUN_DIR/jobs.json}"
  if [ "$jobs_file" = "$RUN_DIR/jobs.json" ]; then
    prepare_jobs_json
  fi
  write_cache_tool
  rm -f "$RUN_DIR/copy-progress.json"
  python3 "$RUN_DIR/cache_tool.py" copy "$jobs_file" "$src_root" "$dst_root" "$RUN_DIR/copy-progress.json" "$VERIFY_SHA256" \
    >"$RUN_DIR/copy.log" 2>&1 &
  local pid=$!
  local t0=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    local elapsed=$(( $(date +%s) - t0 ))
    local line=""
    if [ -f "$RUN_DIR/copy-progress.json" ]; then
      line=$(python3 - "$RUN_DIR/copy-progress.json" "$elapsed" <<'PY' 2>/dev/null || true
import json,sys
with open(sys.argv[1]) as f: d=json.load(f)
done=int(d.get('done_bytes',0)); total=max(1,int(d.get('total_bytes',1)))
elapsed=max(1,int(sys.argv[2]))
rel=d.get('current_rel') or 'preparing'
speed=done/1024/1024/elapsed
print(f"{rel}: {done/1024/1024:.0f}/{total/1024/1024:.0f} MiB ({100.0*done/total:.1f}%, avg {speed:.1f} MiB/s)")
PY
)
    fi
    write_status "running" "restore" "0.35" "Copying $label: ${line:-starting}, ${elapsed}s"
    sleep 8
  done
  if ! wait "$pid"; then
    cat "$RUN_DIR/copy.log" 2>/dev/null || true
    return 1
  fi
  cat "$RUN_DIR/copy.log" 2>/dev/null || true
}

copy_present_from_drive() {
  local src_root="$1"
  local dst_root="$2"
  prepare_jobs_json
  python3 - "$RUN_DIR/jobs.json" "$src_root" "$RUN_DIR/partial-jobs.json" <<'PY'
import json, os, sys
jobs=json.load(open(sys.argv[1]))
root=sys.argv[2]
avail=[]
for job in jobs:
    p=os.path.join(root, job['rel'])
    if os.path.isfile(p) and os.path.getsize(p)==int(job['size']):
        avail.append(job)
with open(sys.argv[3], 'w', encoding='utf-8') as f:
    json.dump(avail, f)
print(len(avail))
PY
}

jobs_total_mib() {
  python3 - "$RUN_DIR/jobs.json" <<'PY' 2>/dev/null || echo 45100
import json,sys
print(sum(int(j['size']) for j in json.load(open(sys.argv[1])))//1024//1024)
PY
}

monitor_download_process() {
  local pid="$1"
  local label="$2"
  local total_mib="$3"
  local t0=$(date +%s)
  local prev_t=$t0
  local prev_mib=0
  prev_mib=$(du -sm "$LOCAL_ROOT" 2>/dev/null | awk '{print $1}' || echo 0)
  [ -n "$prev_mib" ] || prev_mib=0
  while kill -0 "$pid" 2>/dev/null; do
    local now=$(date +%s)
    local elapsed=$((now - t0))
    local mib=0
    mib=$(du -sm "$LOCAL_ROOT" 2>/dev/null | awk '{print $1}' || echo 0)
    [ -n "$mib" ] || mib=0
    local delta_t=$((now - prev_t))
    local delta_mib=$((mib - prev_mib))
    local rate pct prog
    rate=$(awk -v dm="$delta_mib" -v dt="$delta_t" 'BEGIN{if(dt<=0)dt=1; r=dm/dt; if(r<0)r=0; printf "%.1f",r}')
    pct=$(awk -v m="$mib" -v total="$total_mib" 'BEGIN{if(total<=0)total=1; p=100.0*m/total; if(p>100)p=100; printf "%.1f",p}')
    prog=$(awk -v m="$mib" -v total="$total_mib" 'BEGIN{if(total<=0)total=1; p=0.08+(m/total)*0.72; if(p>0.80) p=0.80; printf "%.2f",p}')
    write_status "running" "restore" "$prog" "$label: ${mib}/${total_mib} MiB (${pct}%, live ${rate} MiB/s, ${elapsed}s)"
    prev_t=$now
    prev_mib=$mib
    sleep 5
  done
  local rc=0
  wait "$pid" || rc=$?
  return "$rc"
}

ensure_aria2() {
  if command -v aria2c >/dev/null 2>&1; then
    return 0
  fi
  echo "[restore] Installing lightweight aria2 for multi-connection Hugging Face download..."
  apt_update_once
  apt-get install -y -qq aria2 >>"$RUN_DIR/apt.log" 2>&1 || return 1
  command -v aria2c >/dev/null 2>&1
}

download_hf_fast() {
  prepare_jobs_json
  write_cache_tool
  if ! ensure_aria2; then
    echo "[restore] warning: aria2c is unavailable; multi-connection direct download cannot start." >&2
    return 1
  fi
  mkdir -p "$LOCAL_ROOT/.hf-fast-stage"
  rm -f "$RUN_DIR/hf-fast.log"
  python3 "$RUN_DIR/cache_tool.py" hf-fast "$MODEL_REPO" "$LOCAL_ROOT" "$RUN_DIR/jobs.json" "$LOCAL_ROOT/.hf-fast-stage" "$VERIFY_SHA256" \
    >"$RUN_DIR/hf-fast.log" 2>&1 &
  local pid=$!
  local total_mib
  total_mib=$(jobs_total_mib)
  if monitor_download_process "$pid" "Hugging Face multi-connection direct download" "$total_mib"; then
    cat "$RUN_DIR/hf-fast.log" 2>/dev/null || true
    if files_ready_in "$LOCAL_ROOT"; then
      return 0
    fi
    return 1
  fi
  echo "[restore] warning: Hugging Face multi-connection direct download failed; trying the next fallback." >&2
  cat "$RUN_DIR/hf-fast.log" 2>/dev/null || true
  return 1
}

install_hf_hub() {
  python3 -m pip install -q --disable-pip-version-check 'huggingface_hub>=0.30' >"$RUN_DIR/pip-hf.log" 2>&1
}

download_hf_hub_once() {
  local mode="$1"
  prepare_jobs_json
  write_cache_tool
  python3 "$RUN_DIR/cache_tool.py" download "$MODEL_REPO" "$LOCAL_ROOT" "$RUN_DIR/jobs.json" "$VERIFY_SHA256" "$mode" \
    >"$RUN_DIR/download-$mode.log" 2>&1 &
  local pid=$!
  local total_mib
  total_mib=$(jobs_total_mib)
  if monitor_download_process "$pid" "Hugging Face hub download ($mode mode)" "$total_mib"; then
    cat "$RUN_DIR/download-$mode.log" 2>/dev/null || true
    return 0
  fi
  tail -n 80 "$RUN_DIR/download-$mode.log" 2>/dev/null || true
  return 1
}

clear_incomplete_hf_fast_stage() {
  if [ -d "$LOCAL_ROOT/.hf-fast-stage/downloads" ]; then
    echo "[restore] Removing incomplete aria2 staging before fallback so the SSD does not store two partial copies."
    rm -rf "$LOCAL_ROOT/.hf-fast-stage/downloads"
  fi
}

download_hf_hub_fallback() {
  clear_incomplete_hf_fast_stage
  if ! install_hf_hub; then
    echo "[restore] warning: failed to install huggingface_hub; see pip-hf.log." >&2
    return 1
  fi
  echo "[restore] Trying huggingface_hub normal mode (accelerated backends are allowed)..."
  if download_hf_hub_once "normal"; then
    return 0
  fi
  echo "[restore] warning: normal huggingface_hub mode failed; falling back to stable single-stream mode." >&2
  download_hf_hub_once "single"
}

copy_partial_drive_files() {
  [ -n "$CACHE_DIR" ] || return 1
  local partial_count
  partial_count=$(copy_present_from_drive "$CACHE_DIR/models" "$LOCAL_ROOT" 2>/dev/null || echo 0)
  if [[ "$partial_count" =~ ^[0-9]+$ ]] && [ "$partial_count" -gt 0 ]; then
    echo "[restore] Drive cache is partial; copying $partial_count complete file(s) with 2 parallel workers, then downloading only missing files."
    if copy_tree_verified "$CACHE_DIR/models" "$LOCAL_ROOT" "partial Drive cache to local SSD" "$RUN_DIR/partial-jobs.json"; then
      return 0
    fi
    echo "[restore] warning: partial Drive cache copy failed; continuing with direct download of missing files." >&2
  else
    echo "[restore] No complete required files found in the Drive cache."
  fi
  return 1
}

save_drive_cache_after_drive_mode_download() {
  [ -n "$CACHE_DIR" ] || return 0
  write_status "running" "restore" "0.86" "Saving missing verified model files back to Google Drive (drive mode only)..."
  echo "[restore] Saving missing model files back to Drive cache (drive mode only)..."
  if copy_tree_verified "$LOCAL_ROOT" "$CACHE_DIR/models" "verified local files to the Drive cache"; then
    write_drive_manifest "$CACHE_DIR" || echo "[restore] warning: Drive manifest generation failed; the local model is still usable." >&2
  else
    echo "[restore] warning: saving the model cache to Drive failed; continuing with the local copy." >&2
  fi
}

acquire_model_files() {
  write_status "running" "restore" "0.05" "Checking local SSD, Hugging Face and Google Drive model cache (model_source=$MODEL_SOURCE, verify_sha256=$VERIFY_SHA256)..."
  mkdir -p "$LOCAL_ROOT"

  if files_ready_in "$LOCAL_ROOT"; then
    CACHE_MODE="local-reuse"
    echo "[restore] Local model files already complete; reusing them."
    write_status "running" "restore" "1.0" "Reusing complete local model files"
    return 0
  fi

  if [ "$MODEL_SOURCE" = "hf-fast" ]; then
    echo "[restore] model_source=hf-fast: trying Hugging Face aria2 multi-connection direct download first; Drive is reserved for binaries/key and emergency fallback."
    write_status "running" "restore" "0.08" "Trying Hugging Face multi-connection direct download first..."
    if download_hf_fast; then
      CACHE_MODE="hf-fast-aria2"
    else
      clear_incomplete_hf_fast_stage
      local recovered=0
      if [ -n "$CACHE_DIR" ] && files_ready_in "$CACHE_DIR/models"; then
        echo "[restore] Direct download failed; complete Drive cache found, recovering with 2 parallel copy workers."
        if copy_tree_verified "$CACHE_DIR/models" "$LOCAL_ROOT" "Drive fallback cache to local SSD"; then
          CACHE_MODE="drive-fallback-after-hf-fast"
          recovered=1
        else
          echo "[restore] warning: Drive fallback copy failed; trying huggingface_hub fallback." >&2
        fi
      fi
      if [ "$recovered" != "1" ]; then
        CACHE_MODE="hf-hub-fallback-after-hf-fast"
        download_hf_hub_fallback || return 1
      fi
    fi
    files_ready_in "$LOCAL_ROOT" || return 1
    echo "[restore] hf-fast mode ready; model files are intentionally not written back to Google Drive."
    write_status "running" "restore" "1.0" "Model files ready via $CACHE_MODE; Drive writeback skipped"
    return 0
  fi

  if [ -n "$CACHE_DIR" ] && files_ready_in "$CACHE_DIR/models"; then
    CACHE_MODE="google-drive-cache"
    echo "[restore] Complete Drive cache found; copying with 2 parallel workers..."
    copy_tree_verified "$CACHE_DIR/models" "$LOCAL_ROOT" "Drive cache to local SSD" || return 1
  else
    local had_partial=0
    if [ -n "$CACHE_DIR" ] && copy_partial_drive_files; then
      had_partial=1
    fi
    write_status "running" "restore" "0.08" "Downloading missing GGUF files with the fast downloader..."
    if download_hf_fast; then
      if [ "$had_partial" = "1" ]; then
        CACHE_MODE="partial-drive-cache+hf-fast"
      elif [ -n "$CACHE_DIR" ]; then
        CACHE_MODE="hf-fast-drive-incomplete"
      else
        CACHE_MODE="hf-fast-no-drive"
      fi
    else
      clear_incomplete_hf_fast_stage
      echo "[restore] warning: fast direct download failed in drive mode; trying huggingface_hub fallback." >&2
      if [ "$had_partial" = "1" ]; then
        CACHE_MODE="partial-drive-cache+hf-hub"
      else
        CACHE_MODE="hf-hub-fallback"
      fi
      download_hf_hub_fallback || return 1
    fi
    files_ready_in "$LOCAL_ROOT" || return 1
    save_drive_cache_after_drive_mode_download
  fi

  files_ready_in "$LOCAL_ROOT" || return 1
  write_status "running" "restore" "1.0" "Model files ready via $CACHE_MODE"
}


write_drive_manifest() {
  local cache_dir="$1"
  prepare_jobs_json
  write_cache_tool
  python3 "$RUN_DIR/cache_tool.py" manifest "$cache_dir/models" "$RUN_DIR/jobs.json" "$cache_dir/manifest.json" "" "$VERIFY_SHA256" \
    >"$RUN_DIR/manifest.log" 2>&1
}

apt_update_once() {
  if [ "${APT_UPDATED:-0}" != "1" ]; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq >"$RUN_DIR/apt.log" 2>&1 || true
    APT_UPDATED=1
  fi
}

install_runtime_packages() {
  apt_update_once
  apt-get install -y -qq zstd ca-certificates curl >>"$RUN_DIR/apt.log" 2>&1 \
    || fail "Failed to install runtime packages (zstd, curl); see apt.log."
}

install_build_packages() {
  apt_update_once
  apt-get install -y -qq zstd cmake ninja-build build-essential git ca-certificates curl >>"$RUN_DIR/apt.log" 2>&1 \
    || fail "Failed to install build packages; see apt.log."
}

extract_archive() {
  local archive="$1"
  rm -rf "$LLAMA_BIN_DIR.tmp"
  mkdir -p "$LLAMA_BIN_DIR.tmp"
  tar -I 'zstd -T0 -d -c' -xf "$archive" -C "$LLAMA_BIN_DIR.tmp" --strip-components=1
  rm -rf "$LLAMA_BIN_DIR"
  mv "$LLAMA_BIN_DIR.tmp" "$LLAMA_BIN_DIR"
}

verify_binary() {
  [ -x "$LLAMA_SERVER" ] || return 1
  local envspec="LD_LIBRARY_PATH=$LLAMA_BIN_DIR/lib:/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}"
  env "$envspec" "$LLAMA_SERVER" --version >>"$RUN_DIR/llama-version.log" 2>&1 || return 1
  env "$envspec" "$LLAMA_SERVER" --list-devices >"$RUN_DIR/devices.log" 2>&1 || return 1
  grep -q 'CUDA' "$RUN_DIR/devices.log"
}

verify_poly_archive_file() {
  local archive="$1"
  [ -f "$archive" ] || return 1
  local got_size got_sha
  got_size=$(file_size "$archive")
  [ "$got_size" = "$POLY_ARCHIVE_SIZE" ] || return 1
  got_sha=$(sha256_of_file "$archive")
  [ "$got_sha" = "$POLY_ARCHIVE_SHA256" ]
}

extract_poly_archive() {
  local archive="$1"
  rm -rf "$POLY_BIN_DIR.tmp"
  mkdir -p "$POLY_BIN_DIR.tmp"
  tar -xzf "$archive" -C "$POLY_BIN_DIR.tmp"
  chmod +x "$POLY_BIN_DIR.tmp/strata-poly" 2>/dev/null || true
  if [ -f "$POLY_BIN_DIR.tmp/strata-vision" ]; then
    chmod +x "$POLY_BIN_DIR.tmp/strata-vision" 2>/dev/null || true
  fi
  rm -rf "$POLY_BIN_DIR"
  mv "$POLY_BIN_DIR.tmp" "$POLY_BIN_DIR"
}

verify_poly_binary() {
  [ -x "$POLY_BIN_DIR/strata-poly" ] || return 1
  local envspec="LD_LIBRARY_PATH=$POLY_BIN_DIR:/usr/lib64-nvidia:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
  local rc=0
  env "$envspec" "$POLY_BIN_DIR/strata-poly" --help >"$RUN_DIR/poly-help.log" 2>&1 || rc=$?
  if [ "$rc" != "0" ] && [ "$rc" != "2" ]; then
    return 1
  fi
  grep -q -- '--basinkv' "$RUN_DIR/poly-help.log"
}

prepare_polystrata_repo() {
  if [ -f "$POLY_REPO_DIR/terminal/serve/server.py" ] && [ -f "$POLY_REPO_DIR/terminal/tools/strata_tokenizer.py" ]; then
    echo "[build] Reusing existing PolyStrata checkout at $POLY_REPO_DIR."
    return 0
  fi
  rm -rf "$POLY_REPO_DIR.tmp"
  if ! git clone --depth 1 --branch "$POLY_REPO_TAG" "$POLY_REPO_URL" "$POLY_REPO_DIR.tmp" >"$RUN_DIR/poly-clone.log" 2>&1; then
    echo "[build] warning: tag clone $POLY_REPO_TAG failed; falling back to main." >>"$RUN_DIR/poly-clone.log"
    rm -rf "$POLY_REPO_DIR.tmp"
    git clone --depth 1 "$POLY_REPO_URL" "$POLY_REPO_DIR.tmp" >>"$RUN_DIR/poly-clone.log" 2>&1 || return 1
  fi
  rm -rf "$POLY_REPO_DIR"
  mv "$POLY_REPO_DIR.tmp" "$POLY_REPO_DIR"
  [ -f "$POLY_REPO_DIR/terminal/serve/server.py" ] && [ -f "$POLY_REPO_DIR/terminal/tools/strata_tokenizer.py" ]
}

ensure_polystrata_python_deps() {
  local missing
  missing=$(python3 - <<'PY' 2>/dev/null || echo "regex jinja2 psutil pillow truststore"
missing = []
for mod, pkg in (("regex", "regex"), ("jinja2", "jinja2"), ("psutil", "psutil"), ("PIL", "pillow"), ("truststore", "truststore")):
    try:
        __import__(mod)
    except Exception:
        missing.append(pkg)
print(" ".join(missing))
PY
)
  if [ -n "$missing" ]; then
    echo "[build] Installing missing PolyStrata Python packages: $missing"
    # shellcheck disable=SC2086
    python3 -m pip install -q --disable-pip-version-check $missing >"$RUN_DIR/pip-poly.log" 2>&1 || return 1
  fi
}

prepare_polystrata_engine() {
  write_status "running" "build" "0.05" "Preparing PolyStrata CUDA 13 prebuilt engine (zero compile)..."
  mkdir -p "$POLY_ROOT"
  local drive_archive=""
  if [ -n "${CACHE_DIR:-}" ] && [ -s "$CACHE_DIR/$POLY_ARCHIVE_NAME" ]; then
    drive_archive="$CACHE_DIR/$POLY_ARCHIVE_NAME"
  fi

  if verify_poly_binary; then
    BUILD_MODE="local-reuse"
    echo "[build] Reusing existing local strata-poly binary."
  elif [ -n "$drive_archive" ] && verify_poly_archive_file "$drive_archive"; then
    BUILD_MODE="google-drive-cache"
    echo "[build] Extracting cached strata-poly from Drive..."
    write_status "running" "build" "0.30" "Extracting cached strata-poly from Drive..."
    extract_poly_archive "$drive_archive" || fail "Failed to extract cached $POLY_ARCHIVE_NAME."
    verify_poly_binary || fail "Cached strata-poly failed verification."
  else
    BUILD_MODE="release-download"
    local tmp_archive="$RUN_DIR/$POLY_ARCHIVE_NAME.tmp"
    local dst_archive="$RUN_DIR/$POLY_ARCHIVE_NAME"
    local dl_ok=0
    write_status "running" "build" "0.20" "Downloading PolyStrata v0.2.20-poly.16 CUDA 13 prebuilt release (145 MB, zero compile)..."
    for attempt in 1 2 3; do
      rm -f "$tmp_archive"
      if curl -fsSL --connect-timeout 15 --max-time 180 "$POLY_RELEASE_URL" -o "$tmp_archive" 2>>"$RUN_DIR/poly-download.log"; then
        if verify_poly_archive_file "$tmp_archive"; then
          mv -f "$tmp_archive" "$dst_archive"
          dl_ok=1
          break
        fi
        echo "PolyStrata archive size/SHA-256 verification failed (attempt $attempt)" >>"$RUN_DIR/poly-download.log"
      else
        echo "curl failed (attempt $attempt)" >>"$RUN_DIR/poly-download.log"
      fi
      sleep $((attempt * 2))
    done
    [ "$dl_ok" = "1" ] || fail "Failed to download and verify $POLY_ARCHIVE_NAME; see poly-download.log."
    extract_poly_archive "$dst_archive" || fail "Failed to extract $POLY_ARCHIVE_NAME."
    verify_poly_binary || fail "Downloaded strata-poly failed verification."
    if [ -n "${CACHE_DIR:-}" ]; then
      write_status "running" "build" "0.55" "Caching verified strata-poly archive to Google Drive..."
      if atomic_copy_file "$dst_archive" "$CACHE_DIR/$POLY_ARCHIVE_NAME" ""; then
        BUILD_MODE="release-download-and-cached"
        echo "[build] Saved $POLY_ARCHIVE_NAME to Drive cache for instant reuse."
      else
        echo "[build] warning: could not save $POLY_ARCHIVE_NAME to Drive cache." >&2
      fi
    fi
    rm -f "$dst_archive" "$tmp_archive"
  fi

  write_status "running" "build" "0.72" "Cloning PolyStrata server ($POLY_REPO_TAG)..."
  prepare_polystrata_repo || fail "Failed to clone PolyStrata repository; see poly-clone.log."
  write_status "running" "build" "0.88" "Checking PolyStrata Python runtime dependencies..."
  ensure_polystrata_python_deps || fail "Failed to install PolyStrata Python dependencies; see pip-poly.log."
  write_status "running" "build" "1.0" "PolyStrata engine and server ready ($BUILD_MODE)"
}

if [ "${QWEN4_SOURCE_ONLY:-0}" != "1" ]; then
# ---------- Stage 1: checks ----------
write_status "running" "check" "0.1" "Checking GPU, port and runtime tools..."
if [ "$API_PORT" = "8080" ]; then
  fail "Port 8080 is reserved by Colab. Choose another api_port."
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  fail "No NVIDIA GPU detected. Please choose an L4 runtime."
fi
GPU_LINE=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -n 1 || true)
[ -n "$GPU_LINE" ] || fail "Unable to query the GPU."
GPU_NAME=$(echo "$GPU_LINE" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $1); print $1}')
GPU_MEM_MIB=$(echo "$GPU_LINE" | awk -F',' '{gsub(/[^0-9]/, "", $2); print $2}')
if [ "${GPU_MEM_MIB:-0}" -lt 22000 ]; then
  fail "GPU $GPU_NAME has only ${GPU_MEM_MIB} MiB; L4 24 GB class memory is required."
fi
if ! [[ "$CONTEXT_SIZE" =~ ^[0-9]+$ ]] || [ "$CONTEXT_SIZE" -lt 8192 ] || [ "$CONTEXT_SIZE" -gt 1048576 ]; then
  fail "context_size must be an integer between 8192 and 1048576."
fi
if ! [[ "$MOE_CACHE_MIB" =~ ^[0-9]+$ ]] || [ "$MOE_CACHE_MIB" -gt 20000 ]; then
  fail "moe_cache_mib must be an integer between 0 and 20000."
fi
if ! [[ "$N_CPU_MOE" =~ ^[0-9]+$ ]] || [ "$N_CPU_MOE" -gt 40 ]; then
  fail "n_cpu_moe must be an integer between 0 and 40."
fi
case "$MOE_MODE" in
  auto|ncmoe|cmoe) ;;
  *) fail "moe_mode must be auto, ncmoe, or cmoe." ;;
esac
case "$ENGRAM_QUANT" in
  Q8_0|IQ4_NL) ;;
  *) fail "engram_quant must be Q8_0 or IQ4_NL." ;;
esac
if [ "$ENGINE" = "polystrata" ] && [ "$PARALLEL" != "1" ]; then
  echo "[check] note: PolyStrata --basinkv uses single-sequence FIFO (--batch 0); ignoring parallel=$PARALLEL and queuing requests cleanly."
  PARALLEL=1
fi

CACHE_DIR=""
if [ -n "$DRIVE_DIR" ]; then
  if [ ! -d "$DRIVE_DIR" ]; then
    fail "Google Drive was connected for this run, but PLUGIN_DRIVE_DIR does not exist on the VM: $DRIVE_DIR"
  fi
  CACHE_DIR="$DRIVE_DIR/$CACHE_SUBDIR"
  DRIVE_CONNECTED=1
  mkdir -p "$CACHE_DIR/models" || fail "Could not create the Drive cache folder: $CACHE_DIR"
  echo "[check] Google Drive cache location: $CACHE_DIR"
else
  echo "[check] Google Drive is not connected for this run; using VM-local cache only."
fi
resolve_api_key
write_status "running" "check" "1.0" "GPU $GPU_NAME (${GPU_MEM_MIB} MiB) verified; engine=$ENGINE; API key source: $API_KEY_SOURCE"

# ---------- Stage 2: model files ----------
if ! acquire_model_files; then
  fail "Model files could not be acquired. Check hf-fast.log, download-normal.log, download-single.log, copy.log, network access, and Drive cache integrity."
fi
if [ "$ENGINE" = "polystrata" ]; then
  ensure_polystrata_shard2_link "$LOCAL_ROOT" || fail "Failed to link shared shard-2 PLE table beside shard 1."
fi

# ---------- Stage 3: engine binary ----------
if [ "$ENGINE" = "polystrata" ]; then
  prepare_polystrata_engine
else
write_status "running" "build" "0.05" "Checking cached sm_89 llama-server..."
ARCHIVE_PATH=""
if [ -n "$CACHE_DIR" ] && [ -s "$CACHE_DIR/$ARCHIVE_NAME" ]; then
  ARCHIVE_PATH="$CACHE_DIR/$ARCHIVE_NAME"
fi

if verify_binary; then
  BUILD_MODE="local-reuse"
  echo "[build] Reusing existing local llama-server; no package installation or compile needed."
  write_status "running" "build" "1.0" "Reusing local sm_89 llama-server"
elif [ -n "$ARCHIVE_PATH" ]; then
  BUILD_MODE="google-drive-cache"
  echo "[build] Extracting cached llama-server from Drive..."
  write_status "running" "build" "0.35" "Extracting cached sm_89 llama-server from Drive..."
  command -v zstd >/dev/null 2>&1 || install_runtime_packages
  extract_archive "$ARCHIVE_PATH" || fail "Failed to extract $ARCHIVE_NAME."
  verify_binary || fail "The cached llama-server does not see CUDA or is incomplete."
  echo "[build] Cached llama-server ready; compile skipped."
  write_status "running" "build" "1.0" "Cached sm_89 llama-server restored"
else
  BUILD_MODE="source-compile"
  echo "[build] No cached binary; compiling llama.cpp master for sm_89..."
  write_status "running" "build" "0.12" "Compiling llama.cpp master for L4 sm_89 (first run only)..."
  install_build_packages
  export PATH="/usr/local/cuda/bin:$PATH"
  command -v nvcc >/dev/null 2>&1 || fail "nvcc was not found; this Colab runtime does not expose the CUDA toolkit."
  rm -rf /content/llama.cpp-src /content/llama-server-l4-sm89 /content/llama-bin
  (
    git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp-src && \
    cd /content/llama.cpp-src && \
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON && \
    cmake --build build --config Release --target llama-server -j"$(nproc)"
  ) >"$RUN_DIR/build.log" 2>&1 &
  BUILD_PID=$!
  build_t0=$(date +%s)
  while kill -0 "$BUILD_PID" 2>/dev/null; do
    elapsed=$(( $(date +%s) - build_t0 ))
    prog=$(awk -v e="$elapsed" 'BEGIN{p=0.12+(e/900.0)*0.65; if(p>0.77) p=0.77; printf "%.2f",p}')
    write_status "running" "build" "$prog" "Compiling sm_89 llama-server (${elapsed}s; first run only)..."
    sleep 15
  done
  if ! wait "$BUILD_PID"; then
    tail -n 80 "$RUN_DIR/build.log" 2>/dev/null || true
    fail "llama.cpp sm_89 compilation failed; see build.log."
  fi
  [ -x /content/llama.cpp-src/build/bin/llama-server ] || fail "Compilation finished but build/bin/llama-server is missing."

  DIST=/content/llama-server-l4-sm89
  mkdir -p "$DIST/bin" "$DIST/lib"
  cp /content/llama.cpp-src/build/bin/llama-server "$DIST/bin/llama-server"
  find /content/llama.cpp-src/build -name 'libggml*.so*' -type f -exec cp {} "$DIST/lib/" \; 2>/dev/null || true
  python3 - "$DIST/bin/llama-server" "$DIST/lib" <<'PY'
import os, shutil, subprocess, sys
binary, libdir = sys.argv[1:3]
try:
    out = subprocess.check_output(["ldd", binary], text=True, stderr=subprocess.DEVNULL)
except Exception:
    out = ""
for line in out.splitlines():
    if "=>" not in line:
        continue
    parts = line.split()
    try:
        path = parts[2]
    except IndexError:
        continue
    base = os.path.basename(path)
    if base.startswith("libcuda"):
        continue
    if ("cuda" in path.lower() or base.startswith(("libcudart", "libcublas", "libcudnn", "libnccl"))) and os.path.exists(path):
        shutil.copy2(path, os.path.join(libdir, base))
PY
  COMMIT=$(cd /content/llama.cpp-src && git rev-parse HEAD)
  python3 - "$DIST/build-info.json" "$COMMIT" <<'PY'
import json, sys, time
path, commit = sys.argv[1:3]
with open(path, "w", encoding="utf-8") as f:
    json.dump({"llama_cpp_commit": commit, "cuda_architectures": "89", "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cmake": "-DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON"}, f, indent=2)
PY
  tar -C /content -cf - llama-server-l4-sm89 | zstd -T0 --fast=3 -q -o "/content/$ARCHIVE_NAME.tmp"
  mv "/content/$ARCHIVE_NAME.tmp" "/content/$ARCHIVE_NAME"
  if [ -n "$CACHE_DIR" ]; then
    write_status "running" "build" "0.86" "Saving compiled sm_89 llama-server to Google Drive cache..."
    atomic_copy_file "/content/$ARCHIVE_NAME" "$CACHE_DIR/$ARCHIVE_NAME" ""       || echo "[build] warning: could not save the compiled binary archive to Drive; continuing with the local build." >&2
  fi
  extract_archive "/content/$ARCHIVE_NAME"
  verify_binary || fail "The newly compiled llama-server does not see CUDA."
  echo "[build] Compiled llama.cpp commit $COMMIT for sm_89."
  write_status "running" "build" "1.0" "sm_89 llama-server compiled and cached"
fi
fi
fi # end QWEN4_SOURCE_ONLY Stage 1-3

# ---------- Stage 4: start inference server ----------
health_ok() {
  python3 - "$API_PORT" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=3) as r:
        data = json.load(r)
    if data.get("status") != "ok":
        sys.exit(1)
    if "loaded" in data and data.get("loaded") is not True:
        sys.exit(1)
    sys.exit(0)
except Exception:
    sys.exit(1)
PY
}

write_polystrata_config() {
  local threads
  threads=$(nproc 2>/dev/null || echo 12)
  python3 - "$POLY_CFG_FILE" "$POLY_BIN_DIR" "$POLY_REPO_DIR" "$POLY_PACK_DIR" "$LOCAL_ROOT" "$MODEL_REL" "$MMPROJ_REL" "$DFLASH2_WEIGHTS_REL" "$ALIAS" "$API_PORT" "$CONTEXT_SIZE" "$threads" "$POLYSTRATA_DRAFTER" "$ENABLE_VISION" "$RUN_DIR/api-key" "$POLY_ENGINE_LOG" "$POLYSTRATA_CONV_CACHE_MIB" "$POLYSTRATA_CONV_CACHE_SLOTS" "$POLYSTRATA_CONV_CACHE_MIN_FREE_MIB" "$POLYSTRATA_PROMPT_CACHE" "$POLYSTRATA_FAST_DRAFT_HEAD" <<'PY'
import json, os, sys

(
    cfg_path, poly_bin_dir, poly_repo_dir, poly_pack_dir,
    local_root, model_rel, mmproj_rel, dflash2_rel,
    alias, api_port_s, ctx_s, threads_s, drafter, vision_s,
    key_path, engine_log,
    conv_cache_mib_s, conv_cache_slots_s, conv_cache_min_free_s,
    prompt_cache_s, fast_draft_head_s,
) = sys.argv[1:22]

with open(key_path, encoding="ascii") as f:
    api_key = f.read().strip()
if not api_key:
    raise SystemExit("api-key file is empty")

lib_dirs = [d for d in (poly_bin_dir, "/usr/lib64-nvidia", "/usr/local/cuda/lib64") if os.path.isdir(d)]
if poly_bin_dir not in lib_dirs:
    lib_dirs.insert(0, poly_bin_dir)

args = [
    "--model", os.path.join(local_root, model_rel),
    "--max-context", str(int(ctx_s)),
    "--threads", str(max(1, int(threads_s))),
    "--prompt-cache", str(max(0, int(prompt_cache_s))),
]
if conv_cache_mib_s == "auto" or int(conv_cache_mib_s) > 0:
    args += [
        "--conversation-cache-mib", conv_cache_mib_s,
        "--conversation-cache-slots", str(max(1, int(conv_cache_slots_s))),
        "--conversation-cache-min-free-mib", str(max(0, int(conv_cache_min_free_s))),
    ]
if drafter == "dflash2":
    args += ["--draft-model", os.path.join(local_root, dflash2_rel)]
elif drafter == "none":
    args.append("--no-draft")
elif drafter != "mtp":
    raise SystemExit(f"unsupported polystrata_drafter: {drafter}")

# Opt-in draft-head speedup (poly.12+/poly.16). Never pass --ple-direct (#685) or --kv with --basinkv.
if fast_draft_head_s == "1" and drafter != "none":
    draft_vocab_path = os.path.join(poly_repo_dir, "terminal", "data", "draft_vocab.bin")
    if os.path.isfile(draft_vocab_path) and os.path.getsize(draft_vocab_path) > 0:
        args += ["--draft-vocab-file", draft_vocab_path, "--draft-head-q4"]
    else:
        sys.stderr.write(f"[backend] warning: draft_vocab.bin missing at {draft_vocab_path}; skipping fast draft head flags.\n")

cfg = {
    "exe": os.path.join(poly_bin_dir, "strata-poly"),
    "cwd": os.path.join(poly_repo_dir, "terminal"),
    "tokenizer": os.path.join(poly_pack_dir, "tokenizer"),
    "model_name": alias,
    "display_name": alias,
    "arch": "qwen4exp",
    "log": engine_log,
    "lib_dirs": lib_dirs,
    "port": int(api_port_s),
    "host": "127.0.0.1",
    "api_key": api_key,
    "basinkv": True,
    "tool_call_recovery": True,
    "undeclared_tool_calls": "call",
    "codex_compaction_cache": True,
    "engine_silence_s": 0,
    "parallel": 1,
    "drafting": "off" if drafter == "none" else drafter,
    "args": args,
}
if drafter == "none":
    cfg["mtp"] = False
if vision_s == "1":
    cfg["vision"] = {
        "exe": os.path.join(poly_bin_dir, "strata-vision"),
        "mmproj": os.path.join(local_root, mmproj_rel),
        "model": os.path.join(local_root, model_rel),
        "gpu": True,
        "max_tokens": 1024,
    }

os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
tmp = cfg_path + ".tmp"
fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o600)
    os.replace(tmp, cfg_path)
    os.chmod(cfg_path, 0o600)
except Exception:
    try:
        os.unlink(tmp)
    except OSError:
        pass
    raise
PY
}

extract_polystrata_tokenizer() {
  if [ -f "$POLY_PACK_DIR/tokenizer/vocab.json" ]; then
    echo "[backend] Reusing extracted PolyStrata tokenizer in $POLY_PACK_DIR/tokenizer."
    return 0
  fi
  mkdir -p "$POLY_PACK_DIR"
  echo "[backend] Extracting PolyStrata tokenizer from shard 1..."
  python3 "$POLY_REPO_DIR/terminal/tools/strata_tokenizer.py" \
    --gguf "$LOCAL_ROOT/$MODEL_REL" \
    --out "$POLY_PACK_DIR" >"$RUN_DIR/tokenizer.log" 2>&1 || return 1
  [ -f "$POLY_PACK_DIR/tokenizer/vocab.json" ]
}

start_polystrata_server() {
  write_polystrata_config
  echo "[backend] Starting PolyStrata serve.server ($MODEL_VARIANT/$QUANT, c=$CONTEXT_SIZE, basinkv=1, drafter=$POLYSTRATA_DRAFTER, fast_draft_head=$POLYSTRATA_FAST_DRAFT_HEAD, prompt_cache=$POLYSTRATA_PROMPT_CACHE, conv_cache=${POLYSTRATA_CONV_CACHE_MIB}MiB/${POLYSTRATA_CONV_CACHE_SLOTS}slots, vision=$ENABLE_VISION, model_name=$ALIAS)"
  env "PYTHONPATH=$POLY_REPO_DIR/terminal" \
      "LD_LIBRARY_PATH=$POLY_BIN_DIR:/usr/lib64-nvidia:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" \
      "STRATA_NO_PRESET=1" \
      python3 -m serve.server \
      --engine strata \
      --config "$POLY_CFG_FILE" \
      --host 127.0.0.1 \
      --port "$API_PORT" >"$SERVER_LOG" 2>&1 </dev/null &
  SERVER_PID=$!
}

kill_server_if_any() {
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}

start_once() {
  local mode="$1"
  local n_cpu="$2"
  local cache_mib="$3"
  local args=(
    -m "$LOCAL_ROOT/$MODEL_REL"
    --ple "$LOCAL_ROOT/$ENGRAM_REL"
    --host 127.0.0.1
    --port "$API_PORT"
    --alias "$ALIAS"
    -c "$CONTEXT_SIZE"
    -np "$PARALLEL"
    -ngl 999
    -ctk q8_0
    -ctv q8_0
    -fa on
    -ub 256
    --load-mode mmap
    --lazy-mode on
    -ot per_layer_token_embd=CPU
    --jinja
    --temp 1.0
    --top-p 0.95
    --top-k 20
    --min-p 0.0
    --fit off
    --slots
    --api-key-file "$RUN_DIR/api-key"
  )
  if [ "$mode" = "cmoe" ]; then
    args+=(-cmoe --moe-cache-mib "$cache_mib" --moe-cache-cpu-share 0.0)
  elif [ "$n_cpu" -gt 0 ]; then
    args+=(-ncmoe "$n_cpu")
    if [ "$cache_mib" -gt 0 ]; then
      args+=(--moe-cache-mib "$cache_mib" --moe-cache-cpu-share 0.0)
    fi
  fi
  if [ "$ENABLE_MTP" = "1" ]; then
    args+=(--spec-type draft-mtp --spec-draft-n-max 3)
  fi
  if [ "$ENABLE_VISION" = "1" ]; then
    args+=(--mmproj "$LOCAL_ROOT/$MMPROJ_REL")
  fi
  printf '%q ' "${args[@]}" > "$RUN_DIR/server.args"
  echo "" >> "$RUN_DIR/server.args"
  echo "[backend] Starting llama-server ($QUANT, c=$CONTEXT_SIZE, mode=$mode, ncmoe=$n_cpu, --moe-cache-mib $cache_mib, mtp=$ENABLE_MTP, vision=$ENABLE_VISION)"
  env "LD_LIBRARY_PATH=$LLAMA_BIN_DIR/lib:/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}" \
    "$LLAMA_SERVER" "${args[@]}" >"$SERVER_LOG" 2>&1 </dev/null &
  SERVER_PID=$!
}

wait_for_server() {
  local label="$1"
  local t0=$(date +%s)
  while true; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      return 1
    fi
    if health_ok; then
      return 0
    fi
    local elapsed=$(( $(date +%s) - t0 ))
    if [ "$elapsed" -gt 1800 ]; then
      return 2
    fi
    local prog
    prog=$(awk -v e="$elapsed" 'BEGIN{p=0.05+(e/720.0)*0.82; if(p>0.87) p=0.87; printf "%.2f",p}')
    write_status "running" "backend" "$prog" "Loading Qwen4 ($QUANT, c=$CONTEXT_SIZE, $label, ${elapsed}s)..."
    if [ "$elapsed" -lt 60 ]; then
      sleep 3
    else
      sleep 10
    fi
  done
}

select_launch_profiles() {
  PROFILES=()
  if [ "$MOE_MODE" = "auto" ]; then
    if [ "$QUANT" = "UD-IQ4_XS" ] || [ "$QUANT" = "GSQ-RCO-IQ3_XXS" ] || [ "$QUANT" = "GSQ-RCO-IQ3_S" ]; then
      if [ "$ENABLE_MTP" = "0" ] && [ "$ENABLE_VISION" = "0" ]; then
        if [ "$CONTEXT_SIZE" -le 131072 ]; then
          PROFILES=("ncmoe:0:0" "ncmoe:1:0" "ncmoe:2:0" "ncmoe:3:512" "ncmoe:4:0" "cmoe:0:14000")
        else
          PROFILES=("ncmoe:3:512" "ncmoe:3:0" "ncmoe:4:0" "cmoe:0:14000" "cmoe:0:13000")
        fi
      elif [ "$ENABLE_MTP" = "0" ] && [ "$ENABLE_VISION" = "1" ]; then
        if [ "$CONTEXT_SIZE" -le 131072 ]; then
          PROFILES=("ncmoe:2:0" "ncmoe:3:0" "ncmoe:5:0" "cmoe:0:13500")
        else
          PROFILES=("ncmoe:5:0" "ncmoe:6:0" "cmoe:0:13500" "cmoe:0:13000")
        fi
      elif [ "$ENABLE_MTP" = "1" ] && [ "$ENABLE_VISION" = "0" ]; then
        PROFILES=("ncmoe:6:0" "cmoe:0:14000" "cmoe:0:13000")
      else
        PROFILES=("cmoe:0:13500" "cmoe:0:13000" "cmoe:0:12000")
      fi
    else
      PROFILES=("cmoe:0:13000" "cmoe:0:12000" "cmoe:0:10500" "cmoe:0:9000")
    fi
  elif [ "$MOE_MODE" = "ncmoe" ]; then
    local next_ncmoe=$((N_CPU_MOE + 1))
    [ "$next_ncmoe" -gt 40 ] && next_ncmoe=40
    PROFILES=("ncmoe:${N_CPU_MOE}:${MOE_CACHE_MIB}" "ncmoe:${N_CPU_MOE}:0" "ncmoe:${next_ncmoe}:0" "cmoe:0:13000")
  else
    local ATTEMPTS=("$MOE_CACHE_MIB")
    if [ "$MOE_CACHE_MIB" -ge 12000 ]; then
      ATTEMPTS+=(13000 12000 10500 9000)
    elif [ "$MOE_CACHE_MIB" -gt 6000 ]; then
      ATTEMPTS+=(8000 6000)
    fi
    local v p seen u
    for v in "${ATTEMPTS[@]}"; do
      p="cmoe:0:$v"
      seen=0
      for u in "${PROFILES[@]:-}"; do [ "$u" = "$p" ] && seen=1; done
      [ "$seen" = "0" ] && PROFILES+=("$p")
    done
  fi
}

start_engram_prewarm() {
  local engram_path="$LOCAL_ROOT/$ENGRAM_REL"
  local log_file="$RUN_DIR/engram-prewarm.log"
  if [ ! -f "$engram_path" ]; then
    ENGRAM_PREWARM_STATUS="skipped-missing"
    echo "[warmup] Background Engram page-cache prewarm skipped (file missing: $engram_path)."
    return 0
  fi
  local check_res
  check_res=$(python3 - "$PROC_MEMINFO_PATH" "$engram_path" <<'PY' 2>/dev/null || echo "0 0 0"
import os, sys
meminfo_path, eng_path = sys.argv[1:3]
avail_bytes = 0
try:
    with open(meminfo_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    avail_bytes = int(parts[1]) * 1024
                break
except Exception:
    avail_bytes = 0
try:
    eng_bytes = os.path.getsize(eng_path)
except OSError:
    eng_bytes = 0
margin = 4 * 1024 * 1024 * 1024
ok = 1 if (eng_bytes > 0 and avail_bytes >= eng_bytes + margin) else 0
print(f"{ok} {avail_bytes} {eng_bytes}")
PY
)
  local ok avail_bytes eng_bytes avail_gib eng_gib
  read -r ok avail_bytes eng_bytes <<<"$check_res"
  avail_gib=$(awk -v b="${avail_bytes:-0}" 'BEGIN{printf "%.2f", b/1073741824}')
  eng_gib=$(awk -v b="${eng_bytes:-0}" 'BEGIN{printf "%.2f", b/1073741824}')
  if [ "$ok" != "1" ]; then
    ENGRAM_PREWARM_STATUS="skipped-low-ram"
    echo "[warmup] Background Engram page-cache prewarm skipped-low-ram (MemAvailable=${avail_gib} GiB, engram=${eng_gib} GiB, require >= engram + 4.00 GiB)."
    return 0
  fi
  ENGRAM_PREWARM_STATUS="started"
  echo "[warmup] Background Engram page-cache prewarm started (file=${engram_path}, size=${eng_gib} GiB, MemAvailable=${avail_gib} GiB)."
  local cmd=()
  if command -v ionice >/dev/null 2>&1 && ionice -c 3 true >/dev/null 2>&1; then
    cmd+=(ionice -c 3)
  fi
  if command -v nice >/dev/null 2>&1 && nice -n 19 true >/dev/null 2>&1; then
    cmd+=(nice -n 19)
  fi
  (
    child_pid=""
    trap '[ -n "$child_pid" ] && kill "$child_pid" 2>/dev/null || true; exit 0' TERM INT
    t0=$(date +%s)
    "${cmd[@]+"${cmd[@]}"}" python3 -c '
import sys
buf = bytearray(16 * 1024 * 1024)
total = 0
with open(sys.argv[1], "rb") as f:
    while True:
        n = f.readinto(buf)
        if not n:
            break
        total += n
print(f"read_bytes={total}")
' "$engram_path" >"$log_file" 2>&1 &
    child_pid=$!
    if wait "$child_pid"; then
      elapsed=$(( $(date +%s) - t0 ))
      echo "[warmup] Background Engram page-cache prewarm completed (${eng_gib} GiB in ${elapsed}s)."
    else
      rc=$?
      echo "[warmup] Background Engram page-cache prewarm stopped (rc=$rc)."
    fi
  ) </dev/null &
  PREWARM_PID=$!
}

if [ "${QWEN4_SOURCE_ONLY:-0}" != "1" ]; then
if [ "$ENGINE" = "polystrata" ]; then
  write_status "running" "backend" "0.05" "Extracting PolyStrata tokenizer from GGUF shard 1..."
  extract_polystrata_tokenizer || {
    cat "$RUN_DIR/tokenizer.log" 2>/dev/null || true
    fail "PolyStrata tokenizer extraction failed; see tokenizer.log."
  }
  : > "$SERVER_LOG"
  start_polystrata_server
  wait_for_server "polystrata:${POLYSTRATA_DRAFTER}:basinkv" || {
    tail -n 50 "$SERVER_LOG" 2>/dev/null || true
    tail -n 30 "$POLY_ENGINE_LOG" 2>/dev/null || true
    fail "PolyStrata server did not become healthy; see server.log and strata-engine.log."
  }
  FINAL_MOE_MODE="polystrata-basinkv"
  FINAL_N_CPU_MOE=0
  FINAL_MOE_CACHE_MIB=0
  ENGRAM_PREWARM_STATUS="not-applicable"
  if [ "$POLYSTRATA_DRAFTER" = "none" ]; then
    ENABLE_MTP=0
  else
    ENABLE_MTP=1
  fi
else
  write_status "running" "backend" "0.03" "Preparing Route-B llama-server launch..."
  select_launch_profiles

  START_OK=0
  for prof in "${PROFILES[@]}"; do
    IFS=':' read -r p_mode p_ncmoe p_cache <<<"$prof"
    kill_server_if_any
    : > "$SERVER_LOG"
    start_once "$p_mode" "$p_ncmoe" "$p_cache"
    wait_for_server "${p_mode}:${p_ncmoe}:${p_cache}"
    rc=$?
    if [ "$rc" = "0" ]; then
      FINAL_MOE_MODE="$p_mode"
      FINAL_N_CPU_MOE="$p_ncmoe"
      FINAL_MOE_CACHE_MIB="$p_cache"
      START_OK=1
      break
    fi
    echo "[backend] start attempt ($prof) did not become healthy (rc=$rc)"
    tail -n 30 "$SERVER_LOG" 2>/dev/null || true
    if grep -q 'invalid argument\|unknown argument\|error: invalid argument' "$SERVER_LOG" 2>/dev/null; then
      fail "llama-server rejected a launch argument; see server.log."
    fi
    kill_server_if_any
    sleep 5
  done
  if [ "$START_OK" != "1" ]; then
    fail "llama-server did not become healthy at any profile tried: ${PROFILES[*]}."
  fi
fi

MODEL_ID=$(python3 - "$API_PORT" "$RUN_DIR/api-key" <<'PY' 2>/dev/null || echo "$ALIAS"
import json,sys,urllib.request
try:
    key=open(sys.argv[2], encoding="ascii").read()
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/models",headers={"Authorization":"Bearer "+key}),timeout=5) as r:
        data=json.load(r)
    print((data.get("data") or [{}])[0].get("id") or "")
except Exception:
    print("")
PY
)
[ -n "$MODEL_ID" ] || MODEL_ID="$ALIAS"
if [ "$ENGINE" = "polystrata" ]; then
  echo "[backend] Healthy (PolyStrata); model id: $MODEL_ID; variant=$MODEL_VARIANT; basinkv=true; drafter=$POLYSTRATA_DRAFTER; fast_draft_head=$POLYSTRATA_FAST_DRAFT_HEAD"
  write_status "running" "backend" "1.0" "PolyStrata healthy (model=$MODEL_ID, variant=$MODEL_VARIANT, basinkv=true, drafter=$POLYSTRATA_DRAFTER)"
else
  echo "[backend] Healthy (llama-cpp); model id: $MODEL_ID; profile=${FINAL_MOE_MODE} ncmoe=${FINAL_N_CPU_MOE} cache=${FINAL_MOE_CACHE_MIB} MiB"
  write_status "running" "backend" "1.0" "llama-server healthy (${FINAL_MOE_MODE}, ncmoe=${FINAL_N_CPU_MOE}, cache=${FINAL_MOE_CACHE_MIB} MiB)"
  start_engram_prewarm
fi

verify_local_api_auth() {
  python3 - "$API_PORT" "$RUN_DIR/api-key" "$ALIAS" <<'PY' >"$RUN_DIR/local-api-verify.log" 2>&1
import json, sys, time, urllib.error, urllib.request
port, key_path, alias = sys.argv[1:4]
key = open(key_path, encoding="ascii").read()
base = f"http://127.0.0.1:{port}"
ua = "curl/8.5.0"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
last_err = "not attempted"
for _ in range(10):
    try:
        unauth_req = urllib.request.Request(f"{base}/v1/models", headers={"User-Agent": ua})
        try:
            with opener.open(unauth_req, timeout=5) as r:
                last_err = f"local unauthenticated probe expected 401, got {r.status}"
        except urllib.error.HTTPError as e:
            if e.code == 401:
                auth_req = urllib.request.Request(
                    f"{base}/v1/models",
                    headers={"Authorization": "Bearer " + key, "User-Agent": ua},
                )
                with opener.open(auth_req, timeout=8) as r:
                    body = json.load(r)
                    data = body.get("data") or []
                    ids = [m.get("id") for m in data if isinstance(m, dict)]
                    if r.status == 200 and alias in ids:
                        print("LOCAL_API_AUTH_OK", base, ids)
                        raise SystemExit(0)
                    last_err = f"local authenticated probe returned HTTP {r.status} with models={ids!r} (expected {alias!r})"
            else:
                last_err = f"local unauthenticated probe expected 401, got {e.code}"
    except SystemExit:
        raise
    except Exception as exc:
        last_err = str(exc)
    time.sleep(1)
raise SystemExit(f"Local API authentication verification failed: {last_err}")
PY
}

# ---------- Stage 5: warm-up and ready ----------
write_status "running" "warmup" "0.25" "Verifying /health, /v1/models auth, and warm-up completion ($ENGINE)..."
if ! verify_local_api_auth; then
  cat "$RUN_DIR/local-api-verify.log" 2>/dev/null || true
  fail "Local API authentication/model check failed during warmup."
fi
if ! python3 - "$API_PORT" "$RUN_DIR/warmup.json" "$RUN_DIR/api-key" "$ENGINE" "$ALIAS" <<'PY' >"$RUN_DIR/warmup.log" 2>&1
import json, sys, urllib.request
port, out_path, key_path, engine, alias = sys.argv[1:6]
api_key = open(key_path, encoding="ascii").read()
if engine == "polystrata":
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/status", headers={"Authorization": "Bearer " + api_key}), timeout=10) as r:
        st = json.load(r)
    if not st.get("loaded"):
        raise SystemExit(f"/v1/status reports loaded={st.get('loaded')!r}")
    payload = {
        "model": alias,
        "messages": [{"role": "user", "content": "请用中文简明解释什么是 KV cache，然后写一个 Python 函数 quicksum(n)，返回 1 到 n 的和。"}],
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "off",
    }
else:
    payload = {
        "model": alias,
        "messages": [{"role": "user", "content": "请用中文简明解释什么是 KV cache，然后写一个 Python 函数 quicksum(n)，返回 1 到 n 的和。"}],
        "max_tokens": 220,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "reasoning_effort": "low",
    }
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
    method="POST",
)
with urllib.request.urlopen(req, timeout=900) as r:
    data = json.load(r)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
timings = data.get("timings") or {}
print(json.dumps({"engine": engine, "chars": len(text), "timings": timings, "prefix": text[:240]}, ensure_ascii=False, indent=2))
if not text.strip():
    raise SystemExit("empty warm-up completion")
PY
then
  cat "$RUN_DIR/warmup.log" 2>/dev/null || true
  fail "Warm-up chat completion failed; see warmup.log and server.log."
fi
cat "$RUN_DIR/warmup.log" 2>/dev/null || true

GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || echo 0)
MEM_LINE=$(free -m | awk '/^Mem:/ {print $3 "/" $2 " MiB"}')
TPS=$(python3 - "$RUN_DIR/warmup.json" <<'PY' 2>/dev/null || echo 0
import json,sys
try:
 d=json.load(open(sys.argv[1])); print(round((d.get('timings') or {}).get('predicted_per_second') or 0,2))
except Exception: print(0)
PY
)
NCTX_SLOT=$(python3 - "$API_PORT" "$RUN_DIR/api-key" "$ENGINE" <<'PY' 2>/dev/null || echo ""
import json,sys,urllib.request
port, key_path, engine = sys.argv[1:4]
try:
 key=open(key_path, encoding="ascii").read()
 if engine == "polystrata":
  with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/status",headers={"Authorization":"Bearer "+key}),timeout=5) as r: d=json.load(r)
  print((d.get('context') or {}).get('native') or d.get('cache_max_tokens') or "")
 else:
  with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/props",headers={"Authorization":"Bearer "+key}),timeout=5) as r: d=json.load(r)
  print((d.get('default_generation_settings') or {}).get('n_ctx') or "")
except Exception: print("")
PY
)
if ! [[ "$NCTX_SLOT" =~ ^[0-9]+$ ]] || [ "$NCTX_SLOT" -le 0 ]; then
  NCTX_SLOT=$((CONTEXT_SIZE / PARALLEL))
fi
write_status "running" "warmup" "1.0" "Warm-up passed (${TPS} tok/s); starting Cloudflare public HTTPS tunnel..."

# ---------- Stage 6: Cloudflare public HTTPS tunnel ----------
write_status "running" "tunnel" "0.2" "Preparing cloudflared for public HTTPS API..."
CLOUDFLARED_BIN="/tmp/cloudflared"
CLOUDFLARED_CACHE=""
if [ -n "$CACHE_DIR" ]; then
  CLOUDFLARED_CACHE="$CACHE_DIR/cloudflared"
fi
fi # end QWEN4_SOURCE_ONLY Stage 4-5

cloudflared_ok() {
  [ -x "$1" ] && "$1" --version >/dev/null 2>&1
}

if [ "${QWEN4_SOURCE_ONLY:-0}" != "1" ]; then
if command -v cloudflared >/dev/null 2>&1 && cloudflared_ok "$(command -v cloudflared)"; then
  CLOUDFLARED_BIN=$(command -v cloudflared)
  CLOUDFLARED_SOURCE="system"
elif [ -n "$CLOUDFLARED_CACHE" ] && [ -s "$CLOUDFLARED_CACHE" ]; then
  if atomic_copy_file "$CLOUDFLARED_CACHE" "$CLOUDFLARED_BIN" "755" && cloudflared_ok "$CLOUDFLARED_BIN"; then
    CLOUDFLARED_SOURCE="drive-cache"
  else
    echo "[tunnel] warning: cached cloudflared is invalid; downloading a fresh copy."
  fi
fi

if [ "$CLOUDFLARED_SOURCE" = "unknown" ]; then
  download_ok=0
  for attempt in 1 2 3; do
    if curl -fsSL --connect-timeout 15 --max-time 120 --retry 2 --retry-delay 2 \
      "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
      -o "$CLOUDFLARED_BIN.tmp"; then
      download_ok=1
      break
    fi
    echo "[tunnel] cloudflared download attempt $attempt failed; retrying."
    sleep $((attempt * 3))
  done
  [ "$download_ok" = "1" ] || fail "Failed to download cloudflared after 3 attempts."
  chmod 755 "$CLOUDFLARED_BIN.tmp"
  mv -f "$CLOUDFLARED_BIN.tmp" "$CLOUDFLARED_BIN"
  cloudflared_ok "$CLOUDFLARED_BIN" || fail "Downloaded cloudflared does not run."
  CLOUDFLARED_SOURCE="downloaded-ephemeral"
  if [ -n "$CLOUDFLARED_CACHE" ]; then
    if atomic_copy_file "$CLOUDFLARED_BIN" "$CLOUDFLARED_CACHE" "755"; then
      CLOUDFLARED_SOURCE="downloaded-and-cached"
      echo "[tunnel] cloudflared saved in the Drive cache for future runs."
    else
      echo "[tunnel] warning: could not save cloudflared to the Drive cache." >&2
    fi
  fi
fi
fi # end QWEN4_SOURCE_ONLY Stage 4-6 prep

resolve_named_tunnel_config() {
  NAMED_TUNNEL_ENABLED=0
  NAMED_TUNNEL_URL=""
  TUNNEL_MODE="quick-tunnel"
  rm -f "$CF_TOKEN_FILE" "$CF_TOKEN_FILE.tmp" 2>/dev/null || true

  if [ "${DRIVE_CONNECTED:-0}" != "1" ] || [ -z "${CACHE_DIR:-}" ]; then
    return 0
  fi
  local src_token="$CACHE_DIR/.cf_tunnel_token"
  local src_url="$CACHE_DIR/.cf_tunnel_url"
  if [ ! -s "$src_token" ]; then
    return 0
  fi

  local parsed_url=""
  if ! parsed_url=$(python3 - "$src_token" "$CF_TOKEN_FILE" "$src_url" <<'PY'
import os, sys, urllib.parse

src_token, dst_token, src_url = sys.argv[1:4]

def read_single_line_ascii(path, label):
    try:
        with open(path, "rb") as f:
            raw = f.read(16385)
    except OSError as exc:
        raise ValueError(f"cannot read {label}: {exc}")
    if len(raw) > 16384:
        raise ValueError(f"{label} exceeds 16 KiB")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise ValueError(f"{label} must be ASCII")
    if text.endswith("\r\n"):
        text = text[:-2]
    elif text.endswith("\n"):
        text = text[:-1]
    if not text or not all(33 <= ord(ch) <= 126 for ch in text):
        raise ValueError(f"{label} must be one line of printable ASCII without whitespace or control characters")
    return text

try:
    token = read_single_line_ascii(src_token, ".cf_tunnel_token")
    if len(token) < 20:
        raise ValueError(".cf_tunnel_token must be at least 20 characters")
    if not os.path.isfile(src_url) or os.path.getsize(src_url) == 0:
        raise ValueError(".cf_tunnel_url is missing or empty")
    url_raw = read_single_line_ascii(src_url, ".cf_tunnel_url").rstrip("/")
    if not url_raw.startswith("https://"):
        raise ValueError(".cf_tunnel_url must start with https://")
    parts = urllib.parse.urlsplit(url_raw)
    if (
        parts.scheme != "https"
        or not parts.netloc
        or not parts.hostname
        or "." not in parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError(".cf_tunnel_url must be a valid https:// URL without credentials, query, or fragment")
except ValueError as exc:
    sys.stderr.write(f"[tunnel] warning: {exc}; falling back to quick tunnel.\n")
    raise SystemExit(1)

os.makedirs(os.path.dirname(dst_token), exist_ok=True)
tmp = dst_token + ".tmp"
try:
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(token.encode("ascii"))
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o600)
    os.replace(tmp, dst_token)
    os.chmod(dst_token, 0o600)
    try:
        dfd = os.open(os.path.dirname(dst_token), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
except Exception as exc:
    try:
        os.unlink(tmp)
    except OSError:
        pass
    sys.stderr.write(f"[tunnel] warning: failed to copy .cf_tunnel_token ({exc}); falling back to quick tunnel.\n")
    raise SystemExit(1)

print(url_raw)
PY
  ); then
    rm -f "$CF_TOKEN_FILE" "$CF_TOKEN_FILE.tmp" 2>/dev/null || true
    return 0
  fi

  if [ -z "$parsed_url" ]; then
    echo "[tunnel] warning: Drive named tunnel URL resolved empty; falling back to quick tunnel." >&2
    rm -f "$CF_TOKEN_FILE" 2>/dev/null || true
    return 0
  fi

  NAMED_TUNNEL_ENABLED=1
  NAMED_TUNNEL_URL="$parsed_url"
  TUNNEL_MODE="named-tunnel"
  echo "[tunnel] Named tunnel configured from Drive cache: $NAMED_TUNNEL_URL"
  if [ "$API_PORT" != "8000" ]; then
    echo "[tunnel] note: API_PORT=$API_PORT differs from default 8000; ensure your Cloudflare named tunnel ingress routes to 127.0.0.1:$API_PORT (server-side default is 127.0.0.1:8000)."
  fi
}

start_tunnel_process() {
  local mode="${1:-$TUNNEL_MODE}"
  if [ -n "${TUNNEL_PID:-}" ] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
  fi
  rm -f "$TUNNEL_LOG"
  if [ "$mode" = "named-tunnel" ]; then
    if [ ! -s "$CF_TOKEN_FILE" ]; then
      echo "[tunnel] warning: named tunnel token file is missing: $CF_TOKEN_FILE" >&2
      return 1
    fi
    "$CLOUDFLARED_BIN" tunnel --no-autoupdate --protocol http2 run --token-file "$CF_TOKEN_FILE" >"$TUNNEL_LOG" 2>&1 &
  else
    "$CLOUDFLARED_BIN" tunnel --no-autoupdate --protocol http2 --url "http://127.0.0.1:$API_PORT" >"$TUNNEL_LOG" 2>&1 &
  fi
  TUNNEL_PID=$!
}

tunnel_url_from_log() {
  grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" 2>/dev/null | head -n1 || true
}

tunnel_registration_seen() {
  grep -q 'Registered tunnel connection' "$TUNNEL_LOG" 2>/dev/null
}

wait_for_tunnel_registration() {
  local timeout_s="${1:-45}"
  local elapsed=0
  while [ "$elapsed" -lt "$timeout_s" ]; do
    if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
      return 1
    fi
    if tunnel_registration_seen; then
      return 0
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done
  return 1
}

verify_public_tunnel() {
  python3 - "$1" "$RUN_DIR/api-key" <<'PY' >"$RUN_DIR/tunnel-verify.log" 2>&1
import json, os, sys, time, urllib.error, urllib.request
base, key_path = sys.argv[1:3]
key = open(key_path, encoding="ascii").read()
ua = "curl/8.5.0"
ok = False
last_err = "not attempted"

proxy_env_present = any(
    os.environ.get(name)
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
)
openers = [("direct", urllib.request.build_opener(urllib.request.ProxyHandler({})))]
if proxy_env_present:
    openers.append(("proxy-env", urllib.request.build_opener()))

def describe_error(exc):
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (404, 530) or 520 <= exc.code <= 599:
            return f"retryable edge/proxy HTTP {exc.code}"
        return f"HTTP {exc.code}"
    text = str(exc).lower()
    if "nxdomain" in text or "name or service not known" in text or "temporary failure in name resolution" in text or "failed to resolve" in text:
        return "retryable DNS/NXDOMAIN resolution failure"
    return str(exc)

for attempt in range(1, 26):
    opener_name, opener = openers[(attempt - 1) % len(openers)]
    unauthorized_ok = False
    try:
        unauth_req = urllib.request.Request(f"{base}/v1/models", headers={"User-Agent": ua})
        try:
            with opener.open(unauth_req, timeout=10) as r:
                last_err = f"{opener_name}: expected 401 without key, got {r.status}"
        except urllib.error.HTTPError as e:
            if e.code == 401:
                unauthorized_ok = True
            else:
                last_err = f"{opener_name}: unauthenticated probe: {describe_error(e)}"
        except Exception as exc:
            last_err = f"{opener_name}: unauthenticated probe: {describe_error(exc)}"
        if not unauthorized_ok:
            time.sleep(2)
            continue
        auth_req = urllib.request.Request(
            f"{base}/v1/models",
            headers={"Authorization": "Bearer " + key, "User-Agent": ua},
        )
        with opener.open(auth_req, timeout=15) as r:
            body = json.load(r)
            if r.status == 200 and body.get("data"):
                ok = True
                break
            last_err = f"{opener_name}: authenticated probe returned HTTP {r.status} without a model list"
    except Exception as exc:
        last_err = f"{opener_name}: authenticated probe: {describe_error(exc)}"
    time.sleep(2)
if not ok:
    raise SystemExit(f"Public tunnel verification failed after 25 retries: {last_err}")
print("PUBLIC_TUNNEL_OK", base)
PY
}

assess_tunnel_candidate() {
  local url="$1"
  local settle_s="${2:-5}"
  if ! wait_for_tunnel_registration 45; then
    echo "[tunnel] warning: cloudflared did not confirm 'Registered tunnel connection' within 45s for $url."
    return 1
  fi
  if [ "$settle_s" = "3" ]; then
    sleep 3
  else
    sleep 5
  fi
  if verify_public_tunnel "$url"; then
    TUNNEL_SELF_VERIFIED=1
    return 0
  fi
  cat "$RUN_DIR/tunnel-verify.log" 2>/dev/null || true
  if kill -0 "$TUNNEL_PID" 2>/dev/null && tunnel_registration_seen; then
    TUNNEL_SELF_VERIFIED=0
    echo "[tunnel] WARNING: the Colab VM could not self-verify the public tunnel within the retry window, but cloudflared is alive, $TUNNEL_MODE URL ($url) is ready, and the tunnel connection is registered; publishing ready instead of killing the healthy inference server."
    write_status "running" "tunnel" "0.95" "cloudflared is registered; public self-check is inconclusive, publishing API without killing server"
    return 0
  fi
  echo "[tunnel] warning: cloudflared exited or lost registration while public verification was running."
  return 1
}

run_tunnel_attempts() {
  local mode="$1"
  local attempt url settle_s
  for attempt in 1 2 3; do
    if [ "$mode" = "named-tunnel" ]; then
      write_status "running" "tunnel" "0.5" "Opening Cloudflare named tunnel with HTTP/2 (attempt $attempt/3)..."
    else
      write_status "running" "tunnel" "0.5" "Opening Cloudflare quick tunnel with HTTP/2 (attempt $attempt/3)..."
    fi
    if ! start_tunnel_process "$mode"; then
      sleep $((attempt * 2))
      continue
    fi
    url=""
    settle_s=5
    if [ "$mode" = "named-tunnel" ]; then
      url="$NAMED_TUNNEL_URL"
      settle_s=3
    else
      for _ in $(seq 1 45); do
        if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
          break
        fi
        url=$(tunnel_url_from_log)
        [ -n "$url" ] && break
        sleep 1
      done
    fi
    if [ -n "$url" ]; then
      write_status "running" "tunnel" "0.78" "Waiting for Cloudflare edge registration before the first public DNS probe..."
      TUNNEL_MODE="$mode"
      if assess_tunnel_candidate "$url" "$settle_s"; then
        PUBLIC_URL="$url"
        PUBLIC_API_BASE="${url}/v1"
        return 0
      fi
    fi
    tail -n 20 "$TUNNEL_LOG" 2>/dev/null || true
    if [ -n "${TUNNEL_PID:-}" ] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
      kill "$TUNNEL_PID" 2>/dev/null || true
      wait "$TUNNEL_PID" 2>/dev/null || true
    fi
    TUNNEL_PID=""
    sleep $((attempt * 4))
  done
  return 1
}

open_verified_tunnel() {
  if ! verify_local_api_auth; then
    cat "$RUN_DIR/local-api-verify.log" 2>/dev/null || true
    fail "Local API authentication check failed before opening the public tunnel."
  fi
  resolve_named_tunnel_config
  if [ "$NAMED_TUNNEL_ENABLED" = "1" ]; then
    if run_tunnel_attempts "named-tunnel"; then
      return 0
    fi
    echo "[tunnel] warning: named tunnel failed after 3 attempts; falling back to Cloudflare quick tunnel." >&2
    NAMED_TUNNEL_ENABLED=0
    TUNNEL_MODE="quick-tunnel"
  fi
  run_tunnel_attempts "quick-tunnel"
}

build_outputs_json() {
  python3 - "$1" "$2" "$MODEL_ID" "$RUN_DIR/api-key" "$API_KEY_SOURCE" "$API_KEY_PERSISTED" "$GPU_NAME" "$GPU_MEM_MIB" "$GPU_USED" "$MEM_LINE" "$CACHE_MODE" "$DRIVE_CONNECTED" "$BUILD_MODE" "$CLOUDFLARED_SOURCE" "$QUANT" "$CONTEXT_SIZE" "$PARALLEL" "$NCTX_SLOT" "$FINAL_MOE_MODE" "$FINAL_N_CPU_MOE" "$FINAL_MOE_CACHE_MIB" "$ENGRAM_QUANT" "$ENABLE_MTP" "$ENABLE_VISION" "$TPS" "$MODEL_SOURCE" "$VERIFY_SHA256" "$TUNNEL_SELF_VERIFIED" "$TUNNEL_MODE" "$ENGRAM_PREWARM_STATUS" "$ENGINE" "$POLYSTRATA_DRAFTER" "$MODEL_VARIANT" "$MODEL_REPO" "$POLYSTRATA_FAST_DRAFT_HEAD" <<'PY'
import json,sys
(pub_api,pub_url,model,key_path,key_source,key_persisted,gpu,total,used,mem,cache,drive_connected,build_mode,cloudflared_source,
 quant,nctx_total,parallel,nctx_slot,moe_mode,n_cpu_moe,moe,engram,mtp,vision,tps,model_source,verify_sha256,tunnel_self_verified,tunnel_mode,engram_prewarm,engine,drafter,model_variant,model_repo,fast_draft_head)=sys.argv[1:]
key=open(key_path, encoding="ascii").read()
show_key = key_source != "user-input"
nctx_i=int(float(nctx_total)); par_i=int(parallel); slot_i=int(float(nctx_slot))
n_cpu_i=int(n_cpu_moe)
full_gpu = (engine == "polystrata" and quant in ("UD-IQ4_XS", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")) or (moe_mode == "ncmoe" and n_cpu_i == 0)
print(json.dumps({
 "engine": engine,
 "model_variant": model_variant,
 "model_repo": model_repo,
 "polystrata_drafter": drafter if engine == "polystrata" else "none",
 "polystrata_fast_draft_head": (engine == "polystrata" and drafter != "none" and fast_draft_head == "1"),
 "basinkv_enabled": engine == "polystrata",
 "public_api_base": pub_api,
 "public_web_ui": pub_url,
 "model_id": model,
 "api_key": key if show_key else "supplied-by-user",
 "api_key_source": key_source,
 "api_key_generated": key_source.startswith("generated-"),
 "api_key_persisted_to_drive": key_persisted == "1",
 "gpu": f"{gpu} ({used}/{total} MiB)",
 "host_memory_used": mem,
 "drive_cache_connected": drive_connected == "1",
 "cache_source": cache,
 "model_source": model_source,
 "verify_sha256": verify_sha256 == "1",
 "binary_source": build_mode,
 "compile_skipped": build_mode != "source-compile",
 "cloudflared_source": cloudflared_source,
 "tunnel_mode": tunnel_mode,
 "tunnel_self_verified": tunnel_self_verified == "1",
 "quant": quant,
 "n_ctx_total": nctx_i,
 "parallel": par_i,
 "per_slot_ctx": slot_i,
 "moe_mode": moe_mode,
 "n_cpu_moe": n_cpu_i,
 "moe_cache_mib": int(moe),
 "full_gpu_layers": full_gpu,
 "engram_quant": engram if engine == "llama-cpp" else "ple-shard2",
 "engram_prewarm": engram_prewarm,
 "mtp_enabled": mtp == "1",
 "vision_enabled": vision == "1",
 "warmup_predicted_per_second": float(tps or 0)
}, ensure_ascii=False))
PY
}

publish_ready_status() {
  local note="${1:-ready}"
  GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || echo "$GPU_USED")
  OUTPUTS_JSON=$(build_outputs_json "$PUBLIC_API_BASE" "$PUBLIC_URL")
  write_status "ready" "tunnel" "1.0" "Qwen4-35B-A3B ($ENGINE, $MODEL_VARIANT/$QUANT) ${note}: ${PUBLIC_API_BASE} (${TPS} tok/s, ctx ${NCTX_SLOT}, tunnel=${TUNNEL_MODE})" "$OUTPUTS_JSON"
}

keep_colab_jupyter_alive() {
  [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null || return 0
  command -v curl >/dev/null 2>&1 || return 0
  curl --noproxy '*' -fsS -m 5 "$COLAB_JUPYTER_KEEPALIVE_URL" >/dev/null 2>&1 || true
}

slots_busy() {
  python3 - "$API_PORT" "$RUN_DIR/api-key" <<'PY' >/dev/null 2>&1
import json,sys,urllib.request
try:
    key=open(sys.argv[2], encoding="ascii").read()
    req=urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/slots",headers={"Authorization":"Bearer "+key})
    with urllib.request.urlopen(req,timeout=5) as r:
        slots=json.load(r)
    sys.exit(0 if isinstance(slots,list) and any(isinstance(s,dict) and s.get("is_processing") for s in slots) else 1)
except Exception:
    sys.exit(1)
PY
}

polystrata_busy() {
  python3 - "$API_PORT" "$RUN_DIR/api-key" <<'PY' >/dev/null 2>&1
import json,sys,urllib.request
try:
    key=open(sys.argv[2], encoding="ascii").read()
    req=urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/status",headers={"Authorization":"Bearer "+key})
    with urllib.request.urlopen(req,timeout=5) as r:
        st=json.load(r)
    act=st.get("activity") if isinstance(st,dict) else None
    in_flight=int((act or {}).get("in_flight") or 0)
    sys.exit(0 if in_flight > 0 else 1)
except Exception:
    sys.exit(1)
PY
}

server_busy() {
  if [ "$ENGINE" = "polystrata" ]; then
    polystrata_busy
  else
    slots_busy
  fi
}

restart_tunnel_if_needed() {
  if [ -n "${TUNNEL_PID:-}" ] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    return 0
  fi
  local now=$(date +%s)
  [ "$now" -lt "$TUNNEL_RETRY_AFTER" ] && return 0
  if [ "$TUNNEL_RECONNECTING" = "0" ]; then
    TUNNEL_RECONNECTING=1
    echo "[tunnel] cloudflared exited; $ENGINE server stays loaded while the tunnel reconnects ($TUNNEL_MODE)."
    local reconnect_outputs="${OUTPUTS_JSON-}"
    [ -n "$reconnect_outputs" ] || reconnect_outputs='{}'
    write_status "ready" "tunnel" "1.0" "$ENGINE server is healthy; Cloudflare $TUNNEL_MODE reconnecting" "$reconnect_outputs"
  fi
  if start_tunnel_process "$TUNNEL_MODE"; then
    local url=""
    local settle_s=5
    if [ "$TUNNEL_MODE" = "named-tunnel" ]; then
      url="$NAMED_TUNNEL_URL"
      [ -n "$url" ] || url="$PUBLIC_URL"
      settle_s=3
    else
      for _ in $(seq 1 25); do
        kill -0 "$TUNNEL_PID" 2>/dev/null || break
        url=$(tunnel_url_from_log)
        [ -n "$url" ] && break
        sleep 1
      done
    fi
    if [ -n "$url" ] && assess_tunnel_candidate "$url" "$settle_s"; then
      PUBLIC_URL="$url"
      PUBLIC_API_BASE="${url}/v1"
      TUNNEL_BACKOFF=15
      TUNNEL_RETRY_AFTER=0
      TUNNEL_RECONNECTING=0
      echo "[tunnel] Cloudflare tunnel recovered ($TUNNEL_MODE): $PUBLIC_API_BASE"
      if [ "$TUNNEL_SELF_VERIFIED" = "1" ]; then
        publish_ready_status "tunnel recovered"
      else
        publish_ready_status "tunnel recovered (public self-check inconclusive)"
      fi
      return 0
    fi
  fi
  if [ -n "${TUNNEL_PID:-}" ] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
  fi
  TUNNEL_PID=""
  TUNNEL_RETRY_AFTER=$((now + TUNNEL_BACKOFF))
  [ "$TUNNEL_BACKOFF" -lt 120 ] && TUNNEL_BACKOFF=$((TUNNEL_BACKOFF * 2))
  echo "[tunnel] reconnect attempt failed; next retry in $((TUNNEL_RETRY_AFTER - now))s."
  return 1
}

if [ "${QWEN4_SOURCE_ONLY:-0}" != "1" ]; then
open_verified_tunnel || fail "Could not establish a Cloudflare tunnel after 3 attempts; the local $ENGINE server is healthy."
if [ "$TUNNEL_SELF_VERIFIED" = "1" ]; then
  publish_ready_status "ready"
else
  publish_ready_status "ready (public tunnel self-check inconclusive)"
fi
echo "[ready] Engine:                 $ENGINE (variant=$MODEL_VARIANT, drafter=$POLYSTRATA_DRAFTER, fast_draft_head=$POLYSTRATA_FAST_DRAFT_HEAD)"
echo "[ready] Public OpenAI API Base: $PUBLIC_API_BASE"
echo "[ready] Public Web Chat UI:     $PUBLIC_URL"
echo "[ready] Tunnel mode:            $TUNNEL_MODE"
echo "[ready] Model ID:               $MODEL_ID"
echo "[ready] Cache:                  model=$CACHE_MODE binary=$BUILD_MODE cloudflared=$CLOUDFLARED_SOURCE"
echo "[ready] Context:                total=$CONTEXT_SIZE parallel=$PARALLEL per-slot=$NCTX_SLOT"
echo "[ready] MoE / Prewarm:          mode=$FINAL_MOE_MODE ncmoe=$FINAL_N_CPU_MOE cache=$FINAL_MOE_CACHE_MIB engram_prewarm=$ENGRAM_PREWARM_STATUS"
echo "[ready] API key source:         $API_KEY_SOURCE (persisted to Drive: $API_KEY_PERSISTED)"
if [ "$API_KEY_SOURCE" != "user-input" ]; then
  echo "[ready] API Key:                $API_KEY"
else
  echo "[ready] API Key:                (using user-supplied secret)"
fi

stop_heartbeat_loop
touch_heartbeat
echo "[keepalive] Colab local Jupyter activity keepalive enabled (prevents ~20m headless reclaim; Playground watchdog limits remain in effect)."
while true; do
  sleep 15
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    tail -n 30 "$SERVER_LOG" 2>/dev/null || true
    fail "$ENGINE server exited unexpectedly."
  fi
  restart_tunnel_if_needed
  now_ka=$(date +%s)
  if [ $((now_ka - LAST_JUPYTER_KEEPALIVE)) -ge "$JUPYTER_KEEPALIVE_INTERVAL" ]; then
    keep_colab_jupyter_alive
    LAST_JUPYTER_KEEPALIVE=$now_ka
  fi
  if server_busy; then
    touch_heartbeat
  fi
done
fi # end QWEN4_SOURCE_ONLY main loop
