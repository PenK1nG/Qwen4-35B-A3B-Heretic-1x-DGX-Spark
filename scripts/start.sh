#!/bin/bash
# Serve the converted checkpoint with Hibana; returns once the API answers.
set -euo pipefail
. "$(dirname "$0")/env.sh"
runtime_env
export MAX_JOBS=${MAX_JOBS:-4}   # compilers at once for Hibana's own small kernels (first start only)

curl -sf --noproxy '*' -m 3 "http://127.0.0.1:$PORT/health" >/dev/null && { echo "already serving on port $PORT"; exit 0; }
[ -f "$WORK/nvfp4-heretic/model.safetensors.index.json" ] || { echo "no converted checkpoint: run scripts/convert_nvfp4.py"; exit 1; }
mkdir -p "$WORK/logs"

# Hibana loads weights by repository id and revision: point those two cache paths at the local directories
link() { mkdir -p "$WORK/hfcache/hub/models--${1//\//--}/snapshots"; ln -sfn "$3" "$WORK/hfcache/hub/models--${1//\//--}/snapshots/$2"; }
link "$BASE_REPO" "$BASE_REV" "$WORK/nvfp4-heretic"
link "$DRAFT_REPO" "$DRAFT_REV" "$WORK/dflash2"

# GB10 has one memory pool for CPU, page cache and GPU: start with the cache empty and watch the load
"$VENV/bin/python" "$REPO/scripts/evict.py" "$WORK"
bash "$REPO/scripts/memguard.sh" > "$WORK/logs/memguard.log" 2>&1 &
guard=$!
trap 'kill $guard 2>/dev/null || true' EXIT

nohup "$VENV/bin/hibana" serve qwen4 --host "$HOST" --port "$PORT" > "$WORK/logs/server.log" 2>&1 < /dev/null &
server=$!
echo "starting (log: $WORK/logs/server.log) ..."
until curl -sf --noproxy '*' -m 3 "http://127.0.0.1:$PORT/health" >/dev/null; do
  if ! kill -0 "$server" 2>/dev/null; then
    echo "the server exited:"; tail -20 "$WORK/logs/server.log"; tail -3 "$WORK/logs/memguard.log"; exit 1
  fi
  sleep 5
done
echo "READY  http://$HOST:$PORT/v1  model qwen4-35b-heretic"
