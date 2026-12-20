#!/bin/bash
# Full analysis pipeline of the active dataset (scripts/run_full_pipeline.py); outputs go to outputs/run_full_pipeline_<tag>/.
# Submit from the project root:   sbatch slurm/run_full_pipeline.sh
# Only some stages:               sbatch slurm/run_full_pipeline.sh --only pca_global pca_local
# A requeued or resubmitted job continues: stages that finished are left out (--resume), and the softness trajectory and the
# local softness go on from their checkpoint files.
#SBATCH --job-name=glass_pipeline
#SBATCH --output=slurm/output_logs/slurm_pipeline_%j.out
#SBATCH --error=slurm/output_logs/slurm_pipeline_%j.err
#SBATCH --time=7-00:00:00
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --requeue

set -e

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate glass_sem_env

cd "$SLURM_SUBMIT_DIR"   # submit from the project root

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg

python -c "
import os
import config
assert os.path.exists(config.TRAJECTORY_FILE), f'Trajectory file not found: {config.TRAJECTORY_FILE}'
print('Trajectory file OK:', config.TRAJECTORY_FILE)
"

echo "== Running the full pipeline on $SLURMD_NODENAME with $SLURM_CPUS_PER_TASK threads =="
python -u scripts/run_full_pipeline.py --resume "$@"