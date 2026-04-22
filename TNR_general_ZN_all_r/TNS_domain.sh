#!/bin/bash
#SBATCH --job-name=HOTRG      # Job name
#SBATCH --output=record/output.log      # Output file
#SBATCH --error=record/error.log        # Error file
#SBATCH --array=1-500      # Array of tasks from 0 to 10 (11 tasks)
#SBATCH --ntasks=1                   # 1 task per job
#SBATCH --time=3:59:59             # Time limit
#SBATCH --partition=secondary       # partition
#SBATCH --cpus-per-task=16           # Number of CPU cores per task
#SBATCH --mem=16G
# Load any necessary modules (if applicable)
# module load <your_module>

# Load CUDA module (adjust to match your system)
set -euo pipefail
cd "$(dirname "$0")"

echo $CUDA_HOME
echo $LD_LIBRARY_PATH
echo "SLURM GPU Allocation: $SLURM_GPUS"
echo "SLURM Node List: $SLURM_JOB_NODELIST"

echo "JAX Device Check:"
python3 -c "
import jax
print('Available devices:', jax.devices())
print('Default backend:', jax.default_backend())
"
srun python3 run_domain_wall_cmi.py \
    --n 8 \
    --batch-size 1\
    --num-samples 20 \
    --chi 10\
    --array-number $SLURM_ARRAY_TASK_ID
