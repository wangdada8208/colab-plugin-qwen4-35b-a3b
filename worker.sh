#!/usr/bin/env bash
# Lightweight bootstrapper; the real worker is fetched from GitHub main.
set -euo pipefail

RUN_DIR="${PLUGIN_RUN_DIR:-/tmp/qwen4-plugin-run}"
STATUS_FILE="${PLUGIN_STATUS_FILE:-$RUN_DIR/status.json}"
HEARTBEAT_FILE="${PLUGIN_HEARTBEAT:-$RUN_DIR/heartbeat}"
EXPECTED_RUN_VERSION="0.6.0"
COMPAT_RUN_VERSION_PREFIX="${EXPECTED_RUN_VERSION%.*}."
mkdir -p "$RUN_DIR"
date -u +%s > "$HEARTBEAT_FILE" 2>/dev/null || true

write_boot_status() {
  python3 - "$STATUS_FILE" "$1" "$2" <<'PY' 2>/dev/null || true
import json, os, sys
path, state, message = sys.argv[1:4]
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump({"state": state, "stage": "check", "progress": 0.05, "message": message}, f)
os.replace(tmp, path)
PY
}

boot_fail() {
  echo "[ERROR] $1" >&2
  write_boot_status failed "$1"
  exit 1
}

write_boot_status running "Fetching Qwen4 worker script..."
RAW_URL="https://raw.githubusercontent.com/wangdada8208/colab-plugin-qwen4-35b-a3b/main/scripts/run.sh"
REPO_URL="https://github.com/wangdada8208/colab-plugin-qwen4-35b-a3b"
TARGET="$RUN_DIR/run.sh"
FETCH_LOG="$RUN_DIR/fetch.log"
: > "$FETCH_LOG"

validate_worker() {
  [ -s "$TARGET.tmp" ] || return 1
  bash -n "$TARGET.tmp" 2>>"$FETCH_LOG" || return 1
  local run_version
  run_version=$(sed -n 's/^QWEN4_RUN_VERSION="\([^"]*\)"$/\1/p' "$TARGET.tmp" | head -n 1)
  [ -n "$run_version" ] || return 1
  case "$run_version" in
    "$COMPAT_RUN_VERSION_PREFIX"*) return 0 ;;
    *) return 1 ;;
  esac
}

fetched=0
for attempt in 1 2 3 4; do
  if curl -fsSL --connect-timeout 15 --max-time 120 "$RAW_URL" -o "$TARGET.tmp" 2>>"$FETCH_LOG"; then
    if validate_worker; then
      fetched=1
      break
    fi
    echo "downloaded worker failed syntax/version validation (attempt $attempt)" >>"$FETCH_LOG"
  else
    echo "curl download failed (attempt $attempt)" >>"$FETCH_LOG"
  fi
  sleep $((attempt * 2))
done

if [ "$fetched" != "1" ]; then
  rm -rf "$RUN_DIR/plugin-repo"
  if git clone --depth 1 "$REPO_URL" "$RUN_DIR/plugin-repo" >>"$FETCH_LOG" 2>&1; then
    cp "$RUN_DIR/plugin-repo/scripts/run.sh" "$TARGET.tmp"
    validate_worker && fetched=1
  fi
fi

if [ "$fetched" != "1" ]; then
  tail -n 30 "$FETCH_LOG" >&2 || true
  boot_fail "Could not fetch a compatible Qwen4 worker script. Check network/proxy access to GitHub, then retry; see fetch.log in the run directory."
fi

chmod +x "$TARGET.tmp"
mv -f "$TARGET.tmp" "$TARGET"
exec bash "$TARGET"
