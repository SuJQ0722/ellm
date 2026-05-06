#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Load .env if present (ports, API keys, etc.)
if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  source "$ROOT_DIR/.env"
  set +a
fi

FRONTEND_HOST="${FRONTEND_HOST:-0.0.0.0}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
BACKEND_HOST="${BACKEND_HOST:-0.0.0.0}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
RUN_SIM="${RUN_SIM:-1}"
USE_UV="${USE_UV:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --frontend-host)
      FRONTEND_HOST="$2"
      shift 2
      ;;
    --frontend-port)
      FRONTEND_PORT="$2"
      shift 2
      ;;
    --backend-host)
      BACKEND_HOST="$2"
      shift 2
      ;;
    --backend-port)
      BACKEND_PORT="$2"
      shift 2
      ;;
    --no-sim)
      RUN_SIM="0"
      shift
      ;;
    --no-uv)
      USE_UV="0"
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

run_py() {
  if [[ "$USE_UV" == "1" ]] && command -v uv >/dev/null 2>&1; then
    uv run --no-sync "$@"
  else
    "$PYTHON_BIN" "$@"
  fi
}

pick_python() {
  if [[ -x "$ROOT_DIR/predict/env/bin/python" ]]; then
    echo "$ROOT_DIR/predict/env/bin/python"
    return
  fi
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    echo "$ROOT_DIR/.venv/bin/python"
    return
  fi
  if command -v python3 >/dev/null 2>&1; then
    command -v python3
    return
  fi
  if command -v python >/dev/null 2>&1; then
    command -v python
    return
  fi
  echo "No Python interpreter found. Install Python 3.9+ or create .venv." >&2
  exit 1
}

PYTHON_BIN="$(pick_python)"
echo "Using Python: $PYTHON_BIN"

if [[ "$USE_UV" == "1" ]] && command -v uv >/dev/null 2>&1; then
  echo "Using uv-managed environment"
  if [[ ! -d "$ROOT_DIR/.venv" ]]; then
    uv venv "$ROOT_DIR/.venv"
  fi
  uv pip install --python "$ROOT_DIR/.venv/bin/python" -r "$ROOT_DIR/requirements.txt"
else
  echo "uv not enabled or not found, using direct python"
fi

if [[ -z "${LLM_API_KEY:-}" ]]; then
  echo "Missing LLM_API_KEY. Set it in .env or environment." >&2
  exit 1
fi

mkdir -p "$ROOT_DIR/llm"

cleanup() {
  local code=$?
  for pid in "${SIM_PID:-}" "${BACK_PID:-}" "${FRONT_PID:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" >/dev/null 2>&1; then
      kill "$pid" >/dev/null 2>&1 || true
    fi
  done
  wait || true
  exit "$code"
}
trap cleanup INT TERM EXIT

run_py "$ROOT_DIR/llm/main.py" --server --host "$BACKEND_HOST" --port "$BACKEND_PORT" > "$ROOT_DIR/llm/agent.log" 2>&1 &
BACK_PID=$!
echo "Backend started, pid=$BACK_PID"

if [[ "$RUN_SIM" == "1" ]]; then
  run_py "$ROOT_DIR/scripts/realtime_data_simulator.py" --backend-base-url "http://127.0.0.1:${BACKEND_PORT}" > "$ROOT_DIR/llm/realtime_sim.log" 2>&1 &
  SIM_PID=$!
  echo "Realtime simulator started, pid=$SIM_PID"
fi

run_py -m http.server "$FRONTEND_PORT" --bind "$FRONTEND_HOST" --directory "$ROOT_DIR" > "$ROOT_DIR/llm/frontend.log" 2>&1 &
FRONT_PID=$!
echo "Frontend started, pid=$FRONT_PID"

echo ""
echo "Frontend URL: http://localhost:${FRONTEND_PORT}"
echo "Backend URL:  http://localhost:${BACKEND_PORT}"
echo ""
echo "Press Ctrl+C to stop all services."

wait "$FRONT_PID"
