#!/usr/bin/env bash
#SBATCH --job-name=cap-control
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the absolute repository root}"
: "${CONTROL_WORK:?Set CONTROL_WORK to the control work directory}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export AF_ROOT="$PROJECT_ROOT/datasets/af"
if [[ "${1:-}" == gate ]]; then
  "$PYTHON_BIN" "$PROJECT_ROOT/experiments/capability_controls/run_control.py" --work "$CONTROL_WORK" --index 0 --gate
else
  "$PYTHON_BIN" "$PROJECT_ROOT/experiments/capability_controls/run_control.py" --work "$CONTROL_WORK" --index "${SLURM_ARRAY_TASK_ID:?Set array index}"
fi
