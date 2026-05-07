#!/bin/bash
#SBATCH --job-name=pom3_sim
#SBATCH --output=/scratch/%u/pom3/logs/pom3_%A_%a.out
#SBATCH --error=/scratch/%u/pom3/logs/pom3_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=general

# SLURM array job script for POM3 bot vs bot simulation
# This script receives experimental parameters via --export from submit_all_experiments.sh
# Expected variables: COMBO_TEMP, COMBO_REASON, COMBO_DEM

# Bash strict mode and error handling
set -euo pipefail

# Configuration
SCRATCH_DIR="/scratch/${USER}/pom3"
VENV_PATH="${HOME}/pom3_env"
TOKEN_PATH="${HOME}/pom3-token.txt"
DATA_CSV="${SCRATCH_DIR}/game1_data_only.csv"

# Per-combination-and-repeat results file to avoid race conditions
RESULTS_CSV="${SCRATCH_DIR}/games_results_temp${COMBO_TEMP}_reason${COMBO_REASON}_dem${COMBO_DEM}_rep${SLURM_ARRAY_TASK_ID}.csv"

# Fallback for SLURM_ARRAY_TASK_COUNT if not defined
TOTAL_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}

# Create necessary directories
mkdir -p ${SCRATCH_DIR}/logs

# Trap SIGTERM for graceful checkpoint on timeout
trap 'echo "Received SIGTERM, checkpointing..."; exit 143' TERM

# Load required modules (adjust for your cluster - check available versions)
module purge
module load shpc/python/3.9.2-slim/module  # Verify this version exists: module avail python

# Activate virtual environment
source ${VENV_PATH}/bin/activate

# Set environment variables
export POM3_TOKEN_PATH=${TOKEN_PATH}
export POM3_LOG_LEVEL=WARNING
export PYTHONUNBUFFERED=1  # Force unbuffered output for real-time logs

# Change to working directory
cd ${SCRATCH_DIR}

# Run simulation with experimental parameters
python -u ${SCRATCH_DIR}/run_simulation.py \
    --data-csv ${DATA_CSV} \
    --results-csv ${RESULTS_CSV} \
    --temperature ${COMBO_TEMP} \
    --reasoning-effort ${COMBO_REASON} \
    --demog-mode ${COMBO_DEM} \
    --repeat-id ${SLURM_ARRAY_TASK_ID} \
    --throttle 0.05 \
    --checkpoint-size 100 \
    --max-runtime-minutes 230

# ============================================================================
# NOTES:
# ============================================================================
# - This script is called by submit_all_experiments.sh with experimental params
# - Each combination+repeat writes to unique CSV file
# - COMBO_TEMP, COMBO_REASON, COMBO_DEM are passed via --export
# - After all jobs complete, merge results per combination or globally
# - Verify Python module version: module avail python
# - Ensure virtualenv exists: source ~/pom3_env/bin/activate && pip list
# - Monitor jobs: squeue -u $USER
# - Check logs: tail -f /scratch/$USER/pom3/logs/pom3_<jobid>_<taskid>.out
# - Cancel jobs: scancel <job_id>
# ============================================================================


# Notes:
# - Adjust --array range to control parallelism (e.g., 0-19 for 20 parallel tasks)
# - Each task processes a subset of games (partitioned by task_id % total_tasks)
# - Increase --throttle if API rate limits are encountered (e.g., 0.1 or 0.2)
# - Reduce --checkpoint-size for more frequent saves (e.g., 50)
# - Set --max-runtime-minutes < wall time to ensure graceful checkpoint before timeout
# - Results from all tasks append to same games_results.csv (thread-safe appends)
# - Monitor logs in /scratch/$USER/pom3/logs/

# Submit with: sbatch run_pom3.slurm
# Check status: squeue -u $USER
# Cancel: scancel <job_id>
