#!/bin/bash
#SBATCH --job-name=banana_sw
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=0-6:00:00
#SBATCH --output=banana_sw_%j.out

# Sliced Wasserstein (10_000 exact reference samples, 1000 projections, p = 1, i.e. sliced W_1) for
# the banana timed blocks: compute only, no plots. Every chain is evaluated at every saved length up
# to 100_000 samples, in parallel over chains using all the cores requested above (--cpus-per-task).
# Each (method, tau, T, run) result is saved to ${OUTPUT}/sw_data/ after every length, so a
# job that runs out of time resumes where it stopped when resubmitted.
# Run after timed_blocks.sh has finished, and plot afterwards with plotting.sh:
#   JOB=$(sbatch --parsable CHMC/pinnacles/banana/timed_blocks.sh)
#   JOB=$(sbatch --parsable --dependency=afterok:${JOB} CHMC/pinnacles/banana/timed_sw.sh)
#   sbatch --dependency=afterok:${JOB} CHMC/pinnacles/banana/plotting.sh
# Rough cost: 1000 chains (4 methods x 5 taus x 5 Ts x 10 runs). AA and Newton stop at 10k samples
# (~25 s each); LF and FPI are extended to AA's wall time and evaluated up to 100k (~140 s each).
# About 13-22 core-hours, so ~1-1.5 h wall time on 16 cores (up to ~3 h if the 10k reference set
# adds a fixed cost per evaluation). Check with --dry_run once the blocks exist.
# Memory is up to ~3 GB per worker on 100k-sample chains.

cd /data/johngallagher/HMC-Research
source ~/.bashrc
conda activate HMC-Research

SCRIPT_DIR=/home/johngallagher/data/HMC-Research/CHMC/scripts/banana
OUTPUT=/scratch/johngallagher/banana_blocks      # must match timed_blocks.sh

python -u ${SCRIPT_DIR}/sliced_wasserstein.py --output ${OUTPUT} --workers ${SLURM_CPUS_PER_TASK}
