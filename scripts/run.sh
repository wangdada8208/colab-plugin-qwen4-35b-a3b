#!/usr/bin/env bash
# Colab Playground worker for unsloth/Qwen4-35B-A3B-GGUF on an L4 runtime.
set -euo pipefail

RUN_DIR="${PLUGIN_RUN_DIR:-/tmp/qwen4-plugin-run}"
STATUS_FILE="${PLUGIN_STATUS_FILE:-$RUN_DIR/status.json}"
HEARTBEAT_FILE="${PLUGIN_HEARTBEAT:-$RUN_DIR/heartbeat}"
DRIVE_DIR="${PLUGIN_DRIVE_DIR:-}"
if [ -z "$DRIVE_DIR" ] && [ -d "/content/drive/MyDrive" ]; then
  DRIVE_DIR="/content/drive/MyDrive"
fi
if [ -n "${PLUGIN_HF_TOKEN:-}" ]; then
  export HF_TOKEN="$PLUGIN_HF_TOKEN"
fi
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1

CACHE_SUBDIR="${PLUGIN_INPUT_CACHE_DIR:-Qwen4-35B-A3B-Cache}"
CACHE_SUBDIR="${CACHE_SUBDIR#/}"
CACHE_SUBDIR="${CACHE_SUBDIR%/}"
[ -z "$CACHE_SUBDIR" ] && CACHE_SUBDIR="Qwen4-35B-A3B-Cache"
case "$CACHE_SUBDIR" in
  *..*) echo "cache_dir must not contain '..'"; exit 2 ;;
esac

CONTEXT_SIZE="${PLUGIN_INPUT_CONTEXT_SIZE:-262144}"
PARALLEL="${PLUGIN_INPUT_PARALLEL:-1}"
case "$PARALLEL" in
  1|2|3|4) ;;
  *) echo "parallel must be 1, 2, 3, or 4 (got: $PARALLEL)"; exit 2 ;;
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
    0|false|no|off) return 1 ;;
    *) return 0 ;;
  esac
}
if bool_enabled "$ENABLE_MTP_IN"; then ENABLE_MTP=1; else ENABLE_MTP=0; fi
if bool_enabled "$ENABLE_VISION_IN"; then ENABLE_VISION=1; else ENABLE_VISION=0; fi

MODEL_REPO="unsloth/Qwen4-35B-A3B-GGUF"
case "$QUANT" in
  UD-IQ4_XS)
    MODEL_REL="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    MODEL_SIZE=20516282464
    MODEL_SHA256="513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c"
    ;;
  UD-Q4_K_XL)
    MODEL_REL="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    MODEL_SIZE=24719106144
    MODEL_SHA256="c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"
    ;;
  *)
    echo "quant must be UD-IQ4_XS or UD-Q4_K_XL (got: $QUANT)"
    exit 2
    ;;
esac
ENGRAM_REL="engram/Qwen4-35B-A3B-engram-${ENGRAM_QUANT}.gguf_file"
MMPROJ_REL="mmproj-BF16.gguf"
ALIAS="Qwen4-35B-A3B"

ENGRAM_Q8_SIZE=21760487616
ENGRAM_IQ4_SIZE=11520258240
MMPROJ_SIZE=902822144
ENGRAM_Q8_SHA256="0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec"
ENGRAM_IQ4_SHA256="da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b"
MMPROJ_SHA256="db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"

LOCAL_ROOT="/content/qwen4-cache"
LLAMA_BIN_DIR="/content/llama-bin"
LLAMA_SERVER="$LLAMA_BIN_DIR/bin/llama-server"
ARCHIVE_NAME="llama-server-l4-sm89.tar.zst"
SERVER_LOG="$RUN_DIR/server.log"

mkdir -p "$RUN_DIR"
API_KEY_INPUT="${PLUGIN_INPUT_API_KEY:-}"
API_KEY_INPUT=$(printf '%s' "$API_KEY_INPUT" | tr -d '\r\n')
if [ -n "$API_KEY_INPUT" ]; then
  if printf '%s' "$API_KEY_INPUT" | grep -q '[[:space:]]'; then
    echo "api_key must be a single-line ASCII string without spaces"
    exit 2
  fi
  API_KEY="$API_KEY_INPUT"
  API_KEY_GENERATED=0
else
  API_KEY="sk-qwen4-$(python3 -c 'import secrets; print(secrets.token_hex(18))')"
  API_KEY_GENERATED=1
fi
printf '%s' "$API_KEY" > "$RUN_DIR/api-key"
chmod 600 "$RUN_DIR/api-key" 2>/dev/null || true
HB_PID=""
SERVER_PID=""
TUNNEL_PID=""
TUNNEL_LOG="$RUN_DIR/cloudflared.log"
PUBLIC_URL=""
CURRENT_STAGE="check"
CACHE_MODE="unknown"
GPU_NAME="unknown"
GPU_MEM_MIB="0"
STOPPING=0
FINAL_MOE_MODE="$MOE_MODE"
FINAL_N_CPU_MOE="$N_CPU_MOE"
FINAL_MOE_CACHE_MIB="$MOE_CACHE_MIB"

write_status() {
  local state="$1"
  local stage="$2"
  local progress="$3"
  local message="$4"
  local outputs_json="${5:-{}}"
  CURRENT_STAGE="$stage"
  python3 - "$STATUS_FILE" "$state" "$stage" "$progress" "$message" "$outputs_json" <<'PY'
import json, os, sys
path, state, stage, progress_s, message, outputs_s = sys.argv[1:7]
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
  if [ -n "${TUNNEL_PID:-}" ] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    kill "$TUNNEL_PID" 2>/dev/null || true
    wait "$TUNNEL_PID" 2>/dev/null || true
  fi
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
trap on_signal SIGTERM SIGINT
trap cleanup EXIT

start_heartbeat_loop

expected_size_for() {
  case "$1" in
    "$MODEL_REL") echo "$MODEL_SIZE" ;;
    engram/*Q8_0.gguf_file) echo "$ENGRAM_Q8_SIZE" ;;
    engram/*IQ4_NL.gguf_file) echo "$ENGRAM_IQ4_SIZE" ;;
    "$MMPROJ_REL") echo "$MMPROJ_SIZE" ;;
    *) echo "0" ;;
  esac
}

expected_sha_for() {
  case "$1" in
    "$MODEL_REL") echo "$MODEL_SHA256" ;;
    engram/*Q8_0.gguf_file) echo "$ENGRAM_Q8_SHA256" ;;
    engram/*IQ4_NL.gguf_file) echo "$ENGRAM_IQ4_SHA256" ;;
    "$MMPROJ_REL") echo "$MMPROJ_SHA256" ;;
    *) echo "" ;;
  esac
}

required_rels() {
  printf '%s\n' "$MODEL_REL" "$ENGRAM_REL"
  if [ "$ENABLE_VISION" = "1" ]; then
    printf '%s\n' "$MMPROJ_REL"
  fi
}

file_size() {
  stat -c '%s' "$1" 2>/dev/null || echo 0
}

files_ready_in() {
  local root="$1"
  local rel path want got
  while IFS= read -r rel; do
    path="$root/$rel"
    want="$(expected_size_for "$rel")"
    got="$(file_size "$path")"
    if [ ! -f "$path" ] || [ "$got" != "$want" ]; then
      return 1
    fi
  done < <(required_rels)
  return 0
}

write_cache_tool() {
  cat > "$RUN_DIR/cache_tool.py" <<'PY'
import hashlib
import json
import os
import shutil
import sys
import time

CHUNK = 8 * 1024 * 1024

def sha256_file(path, progress_path=None, rel="", done0=0, total=0):
    h = hashlib.sha256()
    done = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
            done += len(b)
            if progress_path and done % (64 * 1024 * 1024) < CHUNK:
                write_progress(progress_path, done0 + done, total, rel)
    return h.hexdigest()

def write_progress(path, done, total, rel):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"done_bytes": done, "total_bytes": total, "current_rel": rel, "ts": time.time()}, f)
    os.replace(tmp, path)

def copy_jobs(jobs_path, src_root, dst_root, progress_path):
    with open(jobs_path, encoding="utf-8") as f:
        jobs = json.load(f)
    total = sum(int(j["size"]) for j in jobs)
    done_total = 0
    for job in jobs:
        rel, size, sha = job["rel"], int(job["size"]), job.get("sha256") or ""
        src = os.path.join(src_root, rel)
        dst = os.path.join(dst_root, rel)
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            done_total += size
            write_progress(progress_path, done_total, total, rel)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp"
        h = hashlib.sha256()
        copied = 0
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            while True:
                b = fin.read(CHUNK)
                if not b:
                    break
                fout.write(b)
                h.update(b)
                copied += len(b)
                if copied % (64 * 1024 * 1024) < CHUNK:
                    write_progress(progress_path, done_total + copied, total, rel)
            fout.flush()
            os.fsync(fout.fileno())
        if copied != size:
            try:
                os.remove(tmp)
            finally:
                raise SystemExit(f"size mismatch for {rel}: got {copied}, want {size}")
        digest = h.hexdigest()
        if sha and digest != sha:
            try:
                os.remove(tmp)
            finally:
                raise SystemExit(f"sha256 mismatch for {rel}: got {digest}, want {sha}")
        os.replace(tmp, dst)
        done_total += size
        write_progress(progress_path, done_total, total, rel)
    print(json.dumps({"ok": True, "bytes": total}, sort_keys=True))

def download(repo, root, jobs_path):
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import hf_hub_download
    with open(jobs_path, encoding="utf-8") as f:
        jobs = json.load(f)
    for job in jobs:
        rel, size, sha = job["rel"], int(job["size"]), job.get("sha256") or ""
        dest = os.path.join(root, rel)
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            if not sha or sha256_file(dest) == sha:
                print(f"already complete: {rel}", flush=True)
                continue
            os.remove(dest)
        print(f"downloading: {rel}", flush=True)
        path = hf_hub_download(repo_id=repo, filename=rel, local_dir=root)
        if os.path.getsize(path) != size:
            raise SystemExit(f"downloaded size mismatch for {rel}: {os.path.getsize(path)} != {size}")
        digest = sha256_file(path)
        if sha and digest != sha:
            raise SystemExit(f"downloaded sha256 mismatch for {rel}: {digest} != {sha}")
        print(f"verified: {rel} sha256={digest}", flush=True)
    print(json.dumps({"ok": True}, sort_keys=True))

def manifest(root, jobs_path, out_path, extra_json):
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
    for job in jobs:
        rel = job["rel"]
        p = os.path.join(root, rel)
        files[rel] = {"size": os.path.getsize(p), "sha256": sha256_file(p)}
    extra = {}
    if extra_json and os.path.exists(extra_json):
        with open(extra_json, encoding="utf-8") as f:
            extra = json.load(f)
    doc = {
        "schema": 1,
        "created_by": "colab-plugin-qwen4-35b-a3b",
        "model_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "files": files,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    doc.update(extra)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
    os.replace(tmp, out_path)
    print(json.dumps({"ok": True, "manifest": out_path}, sort_keys=True))

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "copy":
        copy_jobs(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif cmd == "download":
        download(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "manifest":
        manifest(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "")
    else:
        raise SystemExit(f"unknown command: {cmd}")
PY
}

write_jobs_json() {
  python3 -c 'import json, sys
out = sys.argv[1]
jobs = []
for line in sys.stdin:
    line = line.rstrip("\n")
    if not line:
        continue
    rel, size, sha = line.split("\t", 2)
    jobs.append({"rel": rel, "size": int(size), "sha256": sha})
with open(out, "w", encoding="utf-8") as f:
    json.dump(jobs, f, indent=2)' "$RUN_DIR/jobs.json"
}

prepare_jobs_json() {
  local rel sha size
  {
    while IFS= read -r rel; do
      size="$(expected_size_for "$rel")"
      sha="$(expected_sha_for "$rel")"
      printf '%s\t%s\t%s\n' "$rel" "$size" "$sha"
    done < <(required_rels)
  } | write_jobs_json
}
copy_tree_verified() {
  local src_root="$1"
  local dst_root="$2"
  local label="$3"
  prepare_jobs_json
  write_cache_tool
  rm -f "$RUN_DIR/copy-progress.json"
  python3 "$RUN_DIR/cache_tool.py" copy "$RUN_DIR/jobs.json" "$src_root" "$dst_root" "$RUN_DIR/copy-progress.json" \
    >"$RUN_DIR/copy.log" 2>&1 &
  local pid=$!
  local t0=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    local elapsed=$(( $(date +%s) - t0 ))
    local line=""
    if [ -f "$RUN_DIR/copy-progress.json" ]; then
      line=$(python3 - "$RUN_DIR/copy-progress.json" <<'PY' 2>/dev/null || true
import json,sys
with open(sys.argv[1]) as f: d=json.load(f)
done=d.get('done_bytes',0); total=d.get('total_bytes',1)
print(f"{done/1024/1024:.0f}/{total/1024/1024:.0f} MiB ({100.0*done/max(1,total):.1f}%)")
PY
)
    fi
    write_status "running" "restore" "0.35" "Copying $label to local SSD: ${line:-starting}, ${elapsed}s"
    sleep 8
  done
  if ! wait "$pid"; then
    cat "$RUN_DIR/copy.log" 2>/dev/null || true
    fail "Verified copy of $label failed."
  fi
  cat "$RUN_DIR/copy.log" 2>/dev/null || true
}

download_fresh() {
  prepare_jobs_json
  write_cache_tool
  python3 -m pip install -q --disable-pip-version-check 'huggingface_hub>=0.30' >"$RUN_DIR/pip-hf.log" 2>&1 \
    || fail "Failed to install huggingface_hub."
  python3 "$RUN_DIR/cache_tool.py" download "$MODEL_REPO" "$LOCAL_ROOT" "$RUN_DIR/jobs.json" \
    >"$RUN_DIR/download.log" 2>&1 &
  local pid=$!
  local t0=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    local elapsed=$(( $(date +%s) - t0 ))
    local mib=0
    while IFS= read -r rel; do
      local got
      got=$(file_size "$LOCAL_ROOT/$rel")
      mib=$(( mib + got / 1024 / 1024 ))
    done < <(required_rels)
    local prog
    prog=$(awk -v m="$mib" 'BEGIN{p=0.08+(m/45100.0)*0.72; if(p>0.80) p=0.80; printf "%.2f",p}')
    write_status "running" "restore" "$prog" "Downloading model files steadily (single-stream, no hf_transfer): visible ${mib} MiB, ${elapsed}s"
    sleep 15
  done
  if ! wait "$pid"; then
    tail -n 80 "$RUN_DIR/download.log" 2>/dev/null || true
    fail "Model download failed. The downloader uses stable single-stream mode; see download.log."
  fi
  cat "$RUN_DIR/download.log" 2>/dev/null || true
}

write_drive_manifest() {
  local cache_dir="$1"
  prepare_jobs_json
  write_cache_tool
  python3 "$RUN_DIR/cache_tool.py" manifest "$cache_dir/models" "$RUN_DIR/jobs.json" "$cache_dir/manifest.json" \
    >"$RUN_DIR/manifest.log" 2>&1 || echo "[restore] manifest generation failed; files are already verified" >&2
}

install_packages() {
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >"$RUN_DIR/apt.log" 2>&1 || true
  apt-get install -y -qq zstd cmake ninja-build build-essential git ca-certificates curl >>"$RUN_DIR/apt.log" 2>&1 \
    || fail "Failed to install build/runtime packages; see apt.log."
}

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
if ! [[ "$CONTEXT_SIZE" =~ ^[0-9]+$ ]] || [ "$CONTEXT_SIZE" -lt 8192 ]; then
  fail "context_size must be an integer >= 8192."
fi
if ! [[ "$MOE_CACHE_MIB" =~ ^[0-9]+$ ]] || [ "$MOE_CACHE_MIB" -lt 0 ]; then
  fail "moe_cache_mib must be a non-negative integer."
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

if ! command -v zstd >/dev/null 2>&1; then
  install_packages
fi

CACHE_DIR=""
if [ -n "$DRIVE_DIR" ] && [ -d "$DRIVE_DIR" ]; then
  CACHE_DIR="$DRIVE_DIR/$CACHE_SUBDIR"
  echo "[check] Google Drive cache location: $CACHE_DIR"
else
  echo "[check] Google Drive is not mounted; using VM-local cache only."
fi
write_status "running" "check" "1.0" "GPU $GPU_NAME (${GPU_MEM_MIB} MiB) verified"

# ---------- Stage 2: model files ----------
write_status "running" "restore" "0.05" "Checking local SSD and Google Drive model cache..."
mkdir -p "$LOCAL_ROOT"
if [ -n "$CACHE_DIR" ]; then
  mkdir -p "$CACHE_DIR/models"
fi

if files_ready_in "$LOCAL_ROOT"; then
  CACHE_MODE="local-reuse"
  echo "[restore] Local model files already complete; reusing them."
  write_status "running" "restore" "1.0" "Reusing complete local model files"
elif [ -n "$CACHE_DIR" ] && files_ready_in "$CACHE_DIR/models"; then
  CACHE_MODE="google-drive-cache"
  echo "[restore] Complete Drive cache found; copying with SHA-256 verification..."
  copy_tree_verified "$CACHE_DIR/models" "$LOCAL_ROOT" "Drive cache"
  files_ready_in "$LOCAL_ROOT" || fail "Restored local model files are incomplete."
  write_status "running" "restore" "1.0" "Model cache restored from Google Drive"
else
  CACHE_MODE="fresh-download"
  write_status "running" "restore" "0.08" "Cache incomplete; downloading required GGUF files (the quant's bundled table shard is intentionally skipped)..."
  download_fresh
  files_ready_in "$LOCAL_ROOT" || fail "Downloaded model files are incomplete."
  if [ -n "$CACHE_DIR" ]; then
    write_status "running" "restore" "0.86" "Saving verified model cache back to Google Drive..."
    echo "[restore] Saving verified model files back to Drive cache..."
    copy_tree_verified "$LOCAL_ROOT" "$CACHE_DIR/models" "verified local files back to Drive"
    write_drive_manifest "$CACHE_DIR"
  fi
  write_status "running" "restore" "1.0" "Model files downloaded and verified"
fi

# ---------- Stage 3: llama-server binary ----------
write_status "running" "build" "0.05" "Checking cached sm_89 llama-server..."
ARCHIVE_PATH=""
if [ -n "$CACHE_DIR" ] && [ -s "$CACHE_DIR/$ARCHIVE_NAME" ]; then
  ARCHIVE_PATH="$CACHE_DIR/$ARCHIVE_NAME"
fi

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

if verify_binary; then
  echo "[build] Reusing existing local llama-server."
  write_status "running" "build" "1.0" "Reusing local sm_89 llama-server"
elif [ -n "$ARCHIVE_PATH" ]; then
  echo "[build] Extracting cached llama-server from Drive..."
  write_status "running" "build" "0.35" "Extracting cached sm_89 llama-server from Drive..."
  extract_archive "$ARCHIVE_PATH" || fail "Failed to extract $ARCHIVE_NAME."
  verify_binary || fail "The cached llama-server does not see CUDA or is incomplete."
  echo "[build] Cached llama-server ready."
  write_status "running" "build" "1.0" "Cached sm_89 llama-server restored"
else
  echo "[build] No cached binary; compiling llama.cpp master for sm_89..."
  write_status "running" "build" "0.12" "Compiling llama.cpp master for L4 sm_89 (first run only)..."
  install_packages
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
    cp "/content/$ARCHIVE_NAME" "$CACHE_DIR/$ARCHIVE_NAME.tmp"
    mv "$CACHE_DIR/$ARCHIVE_NAME.tmp" "$CACHE_DIR/$ARCHIVE_NAME"
  fi
  extract_archive "/content/$ARCHIVE_NAME"
  verify_binary || fail "The newly compiled llama-server does not see CUDA."
  echo "[build] Compiled llama.cpp commit $COMMIT for sm_89."
  write_status "running" "build" "1.0" "sm_89 llama-server compiled and cached"
fi

# ---------- Stage 4: start llama-server ----------
health_ok() {
  python3 - "$API_PORT" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=3) as r:
        data = json.load(r)
    sys.exit(0 if data.get("status") == "ok" else 1)
except Exception:
    sys.exit(1)
PY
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
    --api-key-file "$RUN_DIR/api-key"
  )
  if [ "$mode" = "cmoe" ]; then
    args+=(-cmoe --moe-cache-mib "$cache_mib" --moe-cache-cpu-share 0.0)
  else
    args+=(-ncmoe "$n_cpu")
    if [ "$cache_mib" -gt 0 ]; then
      args+=(--moe-cache-mib "$cache_mib" --moe-cache-cpu-share 0.0)
    fi
  fi
  if [ "$ENABLE_MTP" = "1" ]; then
    args+=(--spec-type draft-mtp)
  fi
  if [ "$ENABLE_VISION" = "1" ]; then
    args+=(--mmproj "$LOCAL_ROOT/$MMPROJ_REL")
  fi
  printf '%q ' "${args[@]}" > "$RUN_DIR/server.args"
  echo "" >> "$RUN_DIR/server.args"
  echo "[backend] Starting llama-server ($QUANT, mode=$mode, ncmoe=$n_cpu, --moe-cache-mib $cache_mib, mtp=$ENABLE_MTP, vision=$ENABLE_VISION)"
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
    write_status "running" "backend" "$prog" "Loading Qwen4 ($QUANT, 256K, $label, ${elapsed}s)..."
    sleep 10
  done
}

write_status "running" "backend" "0.03" "Preparing Route-B llama-server launch..."
PROFILES=()
if [ "$MOE_MODE" = "auto" ]; then
  if [ "$QUANT" = "UD-IQ4_XS" ]; then
    if [ "$ENABLE_MTP" = "0" ] && [ "$ENABLE_VISION" = "0" ]; then
      PROFILES=("ncmoe:3:512" "ncmoe:3:0" "ncmoe:4:0" "cmoe:0:14000" "cmoe:0:13000")
    elif [ "$ENABLE_MTP" = "0" ] && [ "$ENABLE_VISION" = "1" ]; then
      PROFILES=("ncmoe:5:0" "ncmoe:6:0" "cmoe:0:13500" "cmoe:0:13000")
    elif [ "$ENABLE_MTP" = "1" ] && [ "$ENABLE_VISION" = "0" ]; then
      PROFILES=("ncmoe:6:0" "cmoe:0:14000" "cmoe:0:13000")
    else
      PROFILES=("cmoe:0:13500" "cmoe:0:13000" "cmoe:0:12000")
    fi
  else
    PROFILES=("cmoe:0:13000" "cmoe:0:12000" "cmoe:0:10500" "cmoe:0:9000")
  fi
elif [ "$MOE_MODE" = "ncmoe" ]; then
  PROFILES=("ncmoe:${N_CPU_MOE}:${MOE_CACHE_MIB}" "ncmoe:${N_CPU_MOE}:0" "ncmoe:$((N_CPU_MOE + 1)):0" "cmoe:0:13000")
else
  ATTEMPTS=("$MOE_CACHE_MIB")
  if [ "$MOE_CACHE_MIB" -ge 12000 ]; then
    ATTEMPTS+=(13000 12000 10500 9000)
  elif [ "$MOE_CACHE_MIB" -gt 6000 ]; then
    ATTEMPTS+=(8000 6000)
  fi
  for v in "${ATTEMPTS[@]}"; do
    p="cmoe:0:$v"
    seen=0
    for u in "${PROFILES[@]:-}"; do [ "$u" = "$p" ] && seen=1; done
    [ "$seen" = "0" ] && PROFILES+=("$p")
  done
fi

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

MODEL_ID=$(python3 - "$API_PORT" "$API_KEY" <<'PY' 2>/dev/null || echo "$ALIAS"
import json,sys,urllib.request
try:
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/models",headers={"Authorization":"Bearer "+sys.argv[2]}),timeout=5) as r:
        data=json.load(r)
    print((data.get("data") or [{}])[0].get("id") or "")
except Exception:
    print("")
PY
)
[ -n "$MODEL_ID" ] || MODEL_ID="$ALIAS"
echo "[backend] Healthy; model id: $MODEL_ID; profile=${FINAL_MOE_MODE} ncmoe=${FINAL_N_CPU_MOE} cache=${FINAL_MOE_CACHE_MIB} MiB"
write_status "running" "backend" "1.0" "llama-server healthy (${FINAL_MOE_MODE}, ncmoe=${FINAL_N_CPU_MOE}, cache=${FINAL_MOE_CACHE_MIB} MiB)"

# ---------- Stage 5: warm-up and ready ----------
write_status "running" "warmup" "0.25" "Sending a real Chinese + coding warm-up request with reasoning_effort=low..."
if ! python3 - "$API_PORT" "$RUN_DIR/warmup.json" "$API_KEY" <<'PY' >"$RUN_DIR/warmup.log" 2>&1
import json, sys, urllib.request
port, out_path, api_key = sys.argv[1:4]
payload = {
    "model": "Qwen4-35B-A3B",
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
    headers={"Content-Type": "application/json", "Authorization": "Bearer "+api_key},
    method="POST",
)
with urllib.request.urlopen(req, timeout=900) as r:
    data = json.load(r)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
timings = data.get("timings") or {}
print(json.dumps({"chars": len(text), "timings": timings, "prefix": text[:240]}, ensure_ascii=False, indent=2))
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
NCTX=$(python3 - "$API_PORT" "$API_KEY" <<'PY' 2>/dev/null || echo "$CONTEXT_SIZE"
import json,sys,urllib.request
try:
 with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/props",headers={"Authorization":"Bearer "+sys.argv[2]}),timeout=5) as r: d=json.load(r)
 print((d.get('default_generation_settings') or {}).get('n_ctx') or "")
except Exception: print("")
PY
)
[ -n "$NCTX" ] || NCTX="$CONTEXT_SIZE"
write_status "running" "warmup" "1.0" "Warm-up passed (${TPS} tok/s); starting Cloudflare public HTTPS tunnel..."

# ---------- Stage 6: Cloudflare public HTTPS tunnel ----------
write_status "running" "tunnel" "0.2" "Preparing cloudflared for public HTTPS API..."
CLOUDFLARED_BIN="/tmp/cloudflared"
if command -v cloudflared >/dev/null 2>&1; then
  CLOUDFLARED_BIN=$(command -v cloudflared)
elif [ -n "${DRIVE_DIR:-}" ] && [ -x "$DRIVE_DIR/$CACHE_SUBDIR/cloudflared" ]; then
  cp "$DRIVE_DIR/$CACHE_SUBDIR/cloudflared" "$CLOUDFLARED_BIN"
  chmod +x "$CLOUDFLARED_BIN"
elif [ ! -x "$CLOUDFLARED_BIN" ]; then
  curl -fsSL --retry 3 --retry-delay 2 \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
    -o "$CLOUDFLARED_BIN" || fail "Failed to download cloudflared."
  chmod +x "$CLOUDFLARED_BIN"
fi

write_status "running" "tunnel" "0.5" "Opening Cloudflare quick tunnel to local llama-server..."
rm -f "$TUNNEL_LOG"
"$CLOUDFLARED_BIN" tunnel --no-autoupdate --url "http://127.0.0.1:$API_PORT" >"$TUNNEL_LOG" 2>&1 &
TUNNEL_PID=$!

PUBLIC_URL=""
for _ in $(seq 1 60); do
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    tail -n 30 "$TUNNEL_LOG" 2>/dev/null || true
    fail "cloudflared exited before producing a public URL."
  fi
  PUBLIC_URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" 2>/dev/null | head -n1 || true)
  if [ -n "$PUBLIC_URL" ]; then
    break
  fi
  sleep 1
done
[ -n "$PUBLIC_URL" ] || { tail -n 30 "$TUNNEL_LOG" 2>/dev/null || true; fail "Timed out waiting for Cloudflare tunnel URL."; }

write_status "running" "tunnel" "0.85" "Verifying public HTTPS API auth (401 without key, 200 with Bearer key)..."
if ! python3 - "$PUBLIC_URL" "$API_KEY" <<'PY' >"$RUN_DIR/tunnel-verify.log" 2>&1
import json, sys, time, urllib.error, urllib.request
base, key = sys.argv[1:3]
ok = False
last_err = ""
for _ in range(15):
    try:
        try:
            urllib.request.urlopen(f"{base}/v1/models", timeout=10)
            last_err = "expected 401 without key, got 200"
        except urllib.error.HTTPError as e:
            if e.code != 401:
                last_err = f"expected 401 without key, got {e.code}"
                time.sleep(2)
                continue
        req = urllib.request.Request(f"{base}/v1/models", headers={"Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=15) as r:
            body = json.load(r)
            if r.status == 200 and body.get("data"):
                ok = True
                break
    except Exception as exc:
        last_err = str(exc)
    time.sleep(2)
if not ok:
    raise SystemExit(f"Public tunnel verification failed: {last_err}")
print("PUBLIC_TUNNEL_OK", base)
PY
then
  cat "$RUN_DIR/tunnel-verify.log" 2>/dev/null || true
  fail "Public Cloudflare tunnel verification failed; see tunnel-verify.log."
fi

PUBLIC_API_BASE="${PUBLIC_URL}/v1"
OUTPUTS_JSON=$(python3 - "$PUBLIC_API_BASE" "$PUBLIC_URL" "$MODEL_ID" "$API_KEY" "$API_KEY_GENERATED" "$GPU_NAME" "$GPU_MEM_MIB" "$GPU_USED" "$MEM_LINE" "$CACHE_MODE" "$QUANT" "$NCTX" "$PARALLEL" "$FINAL_MOE_MODE" "$FINAL_N_CPU_MOE" "$FINAL_MOE_CACHE_MIB" "$ENGRAM_QUANT" "$ENABLE_MTP" "$ENABLE_VISION" "$TPS" <<'PY'
import json,sys
pub_api,pub_url,model,api_key,api_key_generated,gpu,total,used,mem,cache,quant,nctx,parallel,moe_mode,n_cpu_moe,moe,engram,mtp,vision,tps=sys.argv[1:]
nctx_i = int(float(nctx))
par_i = int(parallel)
print(json.dumps({
 "public_api_base": pub_api,
 "public_web_ui": pub_url,
 "model_id": model,
 "api_key": api_key if api_key_generated == "1" else "supplied-by-user",
 "api_key_generated": api_key_generated == "1",
 "gpu": f"{gpu} ({used}/{total} MiB)",
 "host_memory_used": mem,
 "cache_source": cache,
 "quant": quant,
 "n_ctx_total": nctx_i,
 "parallel": par_i,
 "per_slot_ctx": nctx_i // max(1, par_i),
 "moe_mode": moe_mode,
 "n_cpu_moe": int(n_cpu_moe),
 "moe_cache_mib": int(moe),
 "engram_quant": engram,
 "mtp_enabled": mtp == "1",
 "vision_enabled": vision == "1",
 "warmup_predicted_per_second": float(tps or 0)
}, ensure_ascii=False))
PY
)
write_status "ready" "tunnel" "1.0" "Qwen4-35B-A3B ($QUANT) ready: ${PUBLIC_API_BASE} (${TPS} tok/s, ctx ${NCTX}, np=${PARALLEL})" "$OUTPUTS_JSON"
echo "[ready] Public OpenAI API Base: $PUBLIC_API_BASE"
echo "[ready] Public Web Chat UI:     $PUBLIC_URL"
echo "[ready] Model ID:               $MODEL_ID"
if [ "$API_KEY_GENERATED" = "1" ]; then
  echo "[ready] Generated API Key:      $API_KEY"
else
  echo "[ready] API Key:                (using user-supplied secret)"
fi

stop_heartbeat_loop
touch_heartbeat
while true; do
  sleep 15
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    tail -n 30 "$SERVER_LOG" 2>/dev/null || true
    fail "llama-server exited unexpectedly."
  fi
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    tail -n 30 "$TUNNEL_LOG" 2>/dev/null || true
    fail "cloudflared tunnel exited unexpectedly."
  fi
  if curl -fsS -m 5 -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:$API_PORT/slots" 2>/dev/null | grep -q '"is_processing"[[:space:]]*:[[:space:]]*true'; then
    touch_heartbeat
  fi
done
