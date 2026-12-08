# Shared by scripts/train_*.sh: start several training runs in the background inside ONE job and wait for all.
# Not meant to be run on its own.
#
#   start <name> <command...>   run the command in the background, appending output to logs/<name>.txt
#   wait_all                    wait for every started run; returns non-zero if any of them failed
#
# If the job is stopped (Ctrl-C / SIGTERM from the scheduler), every run gets SIGTERM too. Rerunning the same
# script resumes each run from runs/<name>/ckpt/latest.pt.

set -uo pipefail
export PYTHONUNBUFFERED=1            # log lines reach logs/*.txt immediately

PIDS=()
NAMES=()

ts() { date '+%F %T'; }

start() {
    local name=$1
    shift
    mkdir -p logs
    echo "[$(ts)] start $name  (log: logs/$name.txt)"
    echo "===== [$(ts)] $*" >> "logs/$name.txt"
    "$@" >> "logs/$name.txt" 2>&1 &
    PIDS+=($!)
    NAMES+=("$name")
    sleep 2                          # stagger start-up (data loading onto the GPU, torch.compile)
}

stop_all() {
    echo "[$(ts)] stop requested: sending SIGTERM to ${#PIDS[@]} run(s)"
    kill -TERM "${PIDS[@]}" 2>/dev/null
    wait
    exit 143
}
trap stop_all INT TERM

wait_all() {
    local failed=0 i code
    for i in "${!PIDS[@]}"; do
        wait "${PIDS[$i]}"
        code=$?
        if [ "$code" -eq 0 ]; then
            echo "[$(ts)] ${NAMES[$i]} finished"
        else
            echo "[$(ts)] ${NAMES[$i]} FAILED (exit $code), see logs/${NAMES[$i]}.txt"
            failed=1
        fi
    done
    return $failed
}

# One environment check up front, then every run uses the synced .venv without re-syncing in parallel.
sync_env() {
    command -v uv >/dev/null || { echo "uv not found on PATH"; exit 1; }
    uv sync --locked --quiet || { echo "uv sync failed"; exit 1; }
}

# train <name> <config> [overrides...]   (TRAIN_SET, if set, is appended to every run's --set)
train() {
    local name=$1 config=$2
    shift 2
    # shellcheck disable=SC2086  # TRAIN_SET is a space-separated list of overrides
    start "$name" uv run --no-sync python train.py --config "$config" --name "$name" --set "$@" ${TRAIN_SET:-}
}
