#!/bin/bash
#SBATCH --job-name=TC
#SBATCH --output=record/%x_%A_%a.out
#SBATCH --error=record/%x_%A_%a.err
#SBATCH --array=1-20
#SBATCH --ntasks=1
#SBATCH --time=3:59:59
#SBATCH --partition=secondary
#SBATCH --cpus-per-task=4
#SBATCH --exclude=ccc0207,ccc0279,ccc0288,ccc0289,ccc0208,ccc0209,ccc0210,ccc0211,ccc0212,ccc0213,ccc0214,ccc0215,ccc0218,ccc0219,ccc0222,ccc0223,ccc0265,ccc0266,ccc0270,ccc0271,ccc0273,ccc0274,ccc0276,ccc0277,ccc0278,ccc0286,ccc0287
#SBATCH --mem=12G
#SBATCH --gres=gpu:1

set -euo pipefail

cd "$(dirname "$0")"
mkdir -p record

# Current construction defaults (override at submit time):
#   sbatch --export=ALL,N=3,BATCH_SIZE=50,NUM_SAMPLES=2000,CHI=4,REGION=AB_M1 TC.sh
N="${N:-4}"
BATCH_SIZE="${BATCH_SIZE:-50}"
NUM_SAMPLES="${NUM_SAMPLES:-2000}"
CHI="${CHI:-4}"
REGION="${REGION:-ABC_M1}"
SVD_EPS="${SVD_EPS:-1e-30}"
UTIL_EPS="${UTIL_EPS:-1e-9}"
MAPMODE="${MAPMODE:-scan}"
ARRAY_ID="${SLURM_ARRAY_TASK_ID:-1}"

echo "SLURM Node List: ${SLURM_JOB_NODELIST:-local}"
echo "PWD: $(pwd)"
which python3
python3 -V

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_GPU_ALLOCATOR=cuda_malloc_async
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-4}"

echo "====== GPU Info ======"
nvidia-smi -L || true
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || true
echo "======================"

PREFIX_ARR="../../scratch/uniform_array${ARRAY_ID}_n${N}_batch${BATCH_SIZE}_numsamp${NUM_SAMPLES}_chi${CHI}_Z2_lenp20_svdeps${SVD_EPS}_utileps${UTIL_EPS}"
PREFIX_DATA="../domain_wall_m1_data/uniform_array${ARRAY_ID}_n${N}_batch${BATCH_SIZE}_numsamp${NUM_SAMPLES}_chi${CHI}_Z2_lenp20_svdeps${SVD_EPS}_utileps${UTIL_EPS}"

ARR_PATH="${PREFIX_ARR}_region_${REGION}_arr_coarse.npy"
RG_PATH="${PREFIX_DATA}_region_${REGION}_RG_scale.npy"
P_PATH="${PREFIX_DATA}_p_arr.npy"

if [[ ! -f "${ARR_PATH}" ]]; then
  echo "Missing saved coarse tensor: ${ARR_PATH}"
  exit 0
fi
if [[ ! -f "${RG_PATH}" ]]; then
  echo "Missing RG scale file: ${RG_PATH}"
  exit 0
fi
if [[ ! -f "${P_PATH}" ]]; then
  echo "Missing p_arr file: ${P_PATH}"
  exit 0
fi

echo "Running tensor contraction for array=${ARRAY_ID}, n=${N}, region=${REGION}"
srun python3 contract_saved_tensors.py \
  --n "${N}" \
  --batch-size "${BATCH_SIZE}" \
  --num-samples "${NUM_SAMPLES}" \
  --chi "${CHI}" \
  --array-number "${ARRAY_ID}" \
  --region "${REGION}" \
  --svd_eps "${SVD_EPS}" \
  --utileps "${UTIL_EPS}" \
  --mapmode "${MAPMODE}"
