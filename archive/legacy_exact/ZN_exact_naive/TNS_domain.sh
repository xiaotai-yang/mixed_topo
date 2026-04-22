#!/bin/bash
#SBATCH --job-name=M1_violation      # Job name
#SBATCH --output=record/output.log      # Output file
#SBATCH --error=record/error.log        # Error file
#SBATCH --array=300-399      # Array of tasks from 0 to 10 (11 tasks)
#SBATCH --ntasks=1                   # 1 task per job
#SBATCH --time=03:59:59             # Time limit
#SBATCH --partition=secondary       # partition
#SBATCH --cpus-per-task=12           # Number of CPU cores per task
#SBATCH --mem=24G
#SBATCH --exclude=ccc0271,ccc0270
#SBATCH --no-requeue
# Load any necessary modules (if applicable)
# module load <your_module>

# Load CUDA module (adjust to match your system)

echo "JAX Device Check:"
export JAX_PLATFORM_NAME="cpu"

python3 -c "import jax; print('Available devices:', jax.devices()); print('Default backend:', jax.default_backend())"

srun python3 domain_wall_m1.py \
    --n 4 \
    --batch-size 1 \
    --num-samples 50 \
    --array-number $SLURM_ARRAY_TASK_ID
