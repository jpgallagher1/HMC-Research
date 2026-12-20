#!/bin/bash
#SBATCH --job-name=lv_blocks
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=0-4:00:00
#SBATCH --array=0-3
#SBATCH --output=lv_blocks_%A_%a.out

# Lotka-Volterra (Hudson Bay lynx-hare, d = 7) timed-blocks sweep with the log-space
# Stormer-Verlet ODE solver (ode_dt = 0.05): taus 0.01 0.02 0.04 x Ts 1 2, 4 runs, 2000 samples,
# saved in 200-sample blocks. One array task per method (--methods); all tasks share OUTPUT and
# write identical metadata.json, since each method has its own subfolder.
# Resubmitting resumes from the last saved block of each chain; to rerun one method: sbatch --array=1 ...
# Data defaults to /data/johngallagher/HMC-Research/hudson-bay-lynx-hare.csv.

cd /data/johngallagher/HMC-Research
source ~/.bashrc
conda activate HMC-Research

SCRIPT_DIR=/home/johngallagher/data/HMC-Research/CHMC/scripts/lotka_volterra
OUTPUT=/scratch/johngallagher/lv_blocks
METHODS=(LF AA Newt FPI)
METHOD=${METHODS[$SLURM_ARRAY_TASK_ID]}
TAUS="0.01 0.02 0.04"
TS="1.0 2.0"

echo "Running Lotka-Volterra timed blocks, method=${METHOD}, taus=${TAUS}, Ts=${TS}"
python -u ${SCRIPT_DIR}/timed_blocks_LV.py --methods ${METHOD} --taus ${TAUS} --Ts ${TS} --output ${OUTPUT}
