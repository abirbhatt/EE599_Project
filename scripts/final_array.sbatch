#!/usr/bin/env bash
#SBATCH --job-name=ee599-final
#SBATCH --array=0-309%8
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=ee599-final-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python_bin="${EE599_PYTHON:-python3.12}"
cell_index=$((SLURM_ARRAY_TASK_ID / 10))
seed_block=$((SLURM_ARRAY_TASK_ID % 10))
for offset in 0 1 2 3 4; do
    seed=$((seed_block * 5 + offset))
    "$python_bin" run_final_cell.py --cell-index "$cell_index" --seed "$seed" --save-traces
done
