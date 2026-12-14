#!/bin/bash
# Start, stop or find the DriftCar driving session (driftsim-live and its live view with the Drive
# panel: the laptop is the car's transmitter, so the car needs no receiver). Used by DriftCar.app.
#
#   scripts/driftcar-app.sh --models                       list the policies to drive (newest first)
#   scripts/driftcar-app.sh --start MODEL [rc|emu] [learn|drive]
#                                                          start in the background and open the live view
#   scripts/driftcar-app.sh --stop                         stop (the car goes to neutral, manual mode)
#   scripts/driftcar-app.sh --status                       print the live view's address if it runs
#
# MODEL is a training run folder (rl_runs/<run>, best.pt) or a live run folder (live_runs/<time>).
# rc: the real car (through the ESP-NOW bridge on USB, else the car's Wi-Fi); emu: the car emulator
# without a receiver, to practise. Logs: ~/Library/Logs/DriftSim/driftcar.log.
set -u
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"   # apps and Finder start with a bare PATH

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="$HOME/Library/Application Support/DriftSim"
LOG_DIR="$HOME/Library/Logs/DriftSim"
PIDFILE="$STATE_DIR/driftcar.pid"
LOG="$LOG_DIR/driftcar.log"
PORT="${DRIFTCAR_PORT:-8770}"
URL="http://127.0.0.1:$PORT/"

find_python() {
    local p
    for p in "$REPO/.venv/bin/python" "$REPO/../.venv/bin/python" \
             "$(command -v python3.11 2>/dev/null)" "$(command -v python3 2>/dev/null)"; do
        if [ -n "$p" ] && [ -x "$p" ] && "$p" -c "import rc_drift_sim.live, serial" >/dev/null 2>&1; then
            echo "$p"
            return 0
        fi
    done
    return 1
}

is_live() { curl -fsS -m 1 "${URL}api/state" 2>/dev/null | grep -q '"episodes"'; }
open_url() { [ -n "${DRIFTSIM_NO_OPEN:-}" ] || open "$1" 2>/dev/null || true; }

cmd="${1:-}"
case "$cmd" in
  --status)
    is_live && echo "$URL" && exit 0
    exit 1
    ;;

  --models)
    cd "$REPO" || exit 2
    for d in $(ls -td live_runs/*/ rl_runs/*/ 2>/dev/null); do
        d="${d%/}"
        if [ -f "$d/best.pt" ] || [ -f "$d/policy.pt" ]; then echo "$d"; fi
    done
    ;;

  --stop)
    if ! is_live; then echo "DriftCar is not running."; rm -f "$PIDFILE"; exit 0; fi
    curl -fsS -m 2 -H 'Content-Type: application/json' -d '{"action":"stop"}' "${URL}api/control" >/dev/null 2>&1
    pid="$(cat "$PIDFILE" 2>/dev/null)"
    for _ in $(seq 1 60); do is_live || break; sleep 0.25; done
    if is_live && [ -n "$pid" ]; then kill -INT "$pid" 2>/dev/null; sleep 2; fi
    rm -f "$PIDFILE"
    echo "DriftCar stopped (the car is in neutral, manual mode)."
    ;;

  --start)
    MODEL="${2:-}"; CAR="${3:-rc}"; LEARN="${4:-learn}"
    if is_live; then open_url "$URL"; echo "$URL"; exit 0; fi
    [ -n "$MODEL" ] || { echo "Which policy? (scripts/driftcar-app.sh --models)" >&2; exit 64; }
    PY="$(find_python)" || { echo "No Python with rc_drift_sim and pyserial. Run: pip install -e \"$REPO[car]\"" >&2; exit 2; }
    args=(--model "$MODEL" --car "$CAR" --dashboard-port "$PORT")
    [ "$CAR" = "emu" ] && args+=(--no-receiver)
    [ "$LEARN" = "drive" ] && args+=(--no-learn)
    mkdir -p "$STATE_DIR" "$LOG_DIR"
    echo "--- $(date '+%Y-%m-%d %H:%M:%S') driftsim-live ${args[*]}" >> "$LOG"
    cd "$REPO" || exit 2
    nohup "$PY" -u -m rc_drift_sim.live "${args[@]}" >> "$LOG" 2>&1 < /dev/null &
    pid=$!
    echo "$pid" > "$PIDFILE"
    for _ in $(seq 1 600); do            # up to 150 s: the learner process and the car link start first
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "DriftCar stopped while starting. Last log lines:" >&2
            tail -n 12 "$LOG" >&2
            rm -f "$PIDFILE"
            exit 3
        fi
        if is_live; then open_url "$URL"; echo "$URL"; exit 0; fi
        sleep 0.25
    done
    echo "DriftCar did not answer within 150 s; see $LOG" >&2
    exit 4
    ;;

  *)
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
    exit 64
    ;;
esac
