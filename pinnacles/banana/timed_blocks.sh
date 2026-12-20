#!/bin/bash
#SBATCH --job-name=banana_blocks
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=0-4:00:00
#SBATCH --array=0-4
#SBATCH --output=banana_blocks_%A_%a.out

# Banana (d = 2) timed-blocks sweep: taus 0.0625 0.1 0.125 0.25 0.5 x Ts 1 2 3 4 5, 10 runs.
# One array task per T (--only_T); every task passes the full grid so metadata.json matches.
# Within a task, AA runs first to 10,000 samples in 200-sample blocks saved incrementally;
# LF and FPI then continue until their cumulative wall time matches AA's.
# Resubmitting resumes from the last saved block of each chain; to rerun one T: sbatch --array=2 ...

cd /data/johngallagher/HMC-Research
source ~/.bashrc
conda activate HMC-Research

SCRIPT_DIR=/home/johngallagher/data/HMC-Research/CHMC/scripts/banana
OUTPUT=/scratch/johngallagher/banana_blocks
TAUS="0.0625 0.1 0.125 0.25 0.5"
TS=(1.0 2.0 3.0 4.0 5.0)
T=${TS[$SLURM_ARRAY_TASK_ID]}

echo "Running banana timed blocks, T=${T}, taus=${TAUS}"
python -u ${SCRIPT_DIR}/timed_blocks.py --taus ${TAUS} --Ts ${TS[@]} --only_T ${T} --output ${OUTPUT}
