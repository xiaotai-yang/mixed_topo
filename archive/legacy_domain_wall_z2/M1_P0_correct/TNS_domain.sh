#!/bin/bash
#SBATCH --job-name=M1_violation      # Job name
#SBATCH --output=record/output.log      # Output file
#SBATCH --error=record/error.log        # Error file
#SBATCH --array=500-510      # Array of tasks from 0 to 10 (11 tasks)
#SBATCH --ntasks=1                   # 1 task per job
#SBATCH --time=03:59:59             # Time limit
#SBATCH --partition=secondary       # partition
#SBATCH --gres=gpu:1                # gpu
#SBATCH --cpus-per-task=8           # Number of CPU cores per task
#SBATCH --mem=8G
#SBATCH --exclude=ccc0286,ccc0287,ccc0215,ccc0324
# Load any necessary modules (if applicable)
# module load <your_module>

# Load CUDA module (adjust to match your system)

echo $CUDA_HOME
echo $LD_LIBRARY_PATH
echo "SLURM GPU Allocation: $SLURM_GPUS"
echo "SLURM Node List: $SLURM_JOB_NODELIST"
nvidia-smi

nvcc --version

echo "JAX Device Check:"
export JAX_PLATFORM_NAME="gpu"
python3 -c "
import jax
print('Available devices:', jax.devices())
print('Default backend:', jax.default_backend())
"
srun python3 domain_wall_m1.py \
    --n 5 \
    --batch-size 200 \
    --num-samples 500000 \
    --array-number $SLURM_ARRAY_TASK_ID
