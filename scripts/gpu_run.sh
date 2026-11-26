#!/usr/bin/env bash
set -euo pipefail

# Run a command as a Slurm step inside an existing GPU allocation.
# Usage:
#   bash scripts/gpu_run.sh python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
#   GPU_JOBID=1234 bash scripts/gpu_run.sh python -m src.train --config configs/synthetic.yaml

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/gpu_env.sh"

JOBID="${GPU_JOBID:-$(squeue -u "$USER" -h -t RUNNING -o "%i" | head -n 1)}"

if [ -z "$JOBID" ]; then
  echo "No running Slurm job found. Submit a batch job or set GPU_JOBID." >&2
  exit 1
fi

echo "Using existing Slurm allocation jobid=$JOBID" >&2
exec srun --jobid="$JOBID" --overlap "$@"
