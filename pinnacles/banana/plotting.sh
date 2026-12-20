#!/bin/bash
#SBATCH --job-name=banana_plots
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=0-00:30:00
#SBATCH --output=banana_plots_%j.out

# Plots only: reads ${OUTPUT}/sw_data written by timed_sw.sh and computes nothing.
# One sliced W1 plot per (tau, T), against time and against iterations, log-log, with
# nanmeans over runs. Plots go to ${OUTPUT}/plot/sw/tau_*/T_*/banana_sw_{time,iter}_loglog.png
# (or plot_ppt/ with --ppt 1). Add --tau ... --T ... to plot only some of the grid.
# --ppt 1 gives the 16 pt slide versions (plot_ppt/); remove it for the regular plots.
# Pipeline:
#   JOB=$(sbatch --parsable CHMC/pinnacles/banana/timed_blocks.sh)
#   JOB=$(sbatch --parsable --dependency=afterok:${JOB} CHMC/pinnacles/banana/timed_sw.sh)
#   sbatch --dependency=afterok:${JOB} CHMC/pinnacles/banana/plotting.sh

cd /data/johngallagher/HMC-Research
source ~/.bashrc
conda activate HMC-Research

SCRIPT_DIR=/home/johngallagher/data/HMC-Research/CHMC/scripts/banana
OUTPUT=/scratch/johngallagher/banana_blocks      # same as timed_blocks.sh and timed_sw.sh

python -u ${SCRIPT_DIR}/plotting.py --output ${OUTPUT} --xaxis time --scale loglog --ppt 1
python -u ${SCRIPT_DIR}/plotting.py --output ${OUTPUT} --xaxis iter --scale loglog --ppt 1
