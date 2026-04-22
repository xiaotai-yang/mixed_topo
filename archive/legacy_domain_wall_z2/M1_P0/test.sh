#!/bin/bash
#SBATCH --job-name=M1_violation      # Job name
#SBATCH --output=record/output.log      # Output file
#SBATCH --error=record/error.log        # Error file
#SBATCH --array=0      # Array of tasks from 0 to 10 (11 tasks)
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


module purge               # get rid of cuda/12.6
# optional: module load nvidia/driver or similar if your site uses it
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"   # should now be empty or driver‑only
python - <<'PY'
import jax, jaxlib, os
print("jax", jax.__version__, "jaxlib", jaxlib.__version__)
print("backend:", jax.default_backend())
print("device list:", jax.devices())
PY

