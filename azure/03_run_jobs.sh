#!/usr/bin/env bash
# Job runner: runs each experiment as a named job on the VM.
# Usage (on the VM):
#   bash azure/03_run_jobs.sh                       # run the default JOBS from config.env
#   bash azure/03_run_jobs.sh exp5_l2_regularization exp3_batch_norm   # run specific jobs
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

# Load config.env (JOBS, etc.)
# shellcheck disable=SC1090
set -a; source "$SCRIPT_DIR/config.env"; set +a

# Activate venv if present
if [ -f "$REPO_DIR/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$REPO_DIR/.venv/bin/activate"
fi

# Jobs: CLI args override the config default
if [ "$#" -gt 0 ]; then
    JOB_LIST=("$@")
else
    # shellcheck disable=SC2206
    JOB_LIST=($JOBS)
fi

LOG_DIR="$SCRIPT_DIR/job_logs"
mkdir -p "$LOG_DIR"
MANIFEST="$LOG_DIR/manifest.tsv"
if [ ! -f "$MANIFEST" ]; then
    printf "job\tstatus\tseconds\tstarted\n" > "$MANIFEST"
fi

PYTHON_BIN="$(command -v python3 || command -v python)"

echo "============================================================"
echo " Running ${#JOB_LIST[@]} job(s): ${JOB_LIST[*]}"
echo " Python: $PYTHON_BIN"
echo "============================================================"

declare -a SUMMARY
for job in "${JOB_LIST[@]}"; do
    log_file="$LOG_DIR/${job}.log"
    started="$(date '+%Y-%m-%d %H:%M:%S')"
    echo ""
    echo ">>> JOB START: $job   ($started)"
    echo "    log: $log_file"

    start_ts=$(date +%s)
    if "$PYTHON_BIN" run_experiment.py "$job" >"$log_file" 2>&1; then
        status="PASS"
    else
        status="FAIL"
    fi
    end_ts=$(date +%s)
    dur=$((end_ts - start_ts))

    printf "%s\t%s\t%s\t%s\n" "$job" "$status" "$dur" "$started" >> "$MANIFEST"
    echo "<<< JOB $status: $job   (${dur}s)"
    SUMMARY+=("$status  $job  ${dur}s")
done

echo ""
echo "============================================================"
echo " JOB SUMMARY"
echo "============================================================"
for line in "${SUMMARY[@]}"; do
    echo "  $line"
done
echo ""
echo "Manifest: $MANIFEST"
echo "Per-job logs: $LOG_DIR/<job>.log"
echo "Results: logs/  models/  reports/"
