#!/bin/bash -l
#SBATCH --job-name=baseline_sweep
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-vs653
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --array=0-37%3
#SBATCH --output=baseline_sweep.%A_%a.log

# BLIP and DETR motion blur sweep: 2 clean runs + 2 models x 2 blur types x 3 levels x 3 seeds = 38 runs.
# One array task = one run. Mirrors run_florence_sweep.sh.
#
# Quick test on 20 images (clean BLIP and DETR only):
#   sbatch --array=0-1 --export=ALL,LIMIT=20 run_baseline_sweep.sh
set -euo pipefail

# List of runs: "model blur_type blur_px seed". The levels match BLUR_SETTINGS in src/config.py (frozen).
runs=("blip_captioning none 0 0" "detr_detection none 0 0")
for model in blip_captioning detr_detection; do
  for blur_type in linear shake; do
    for px in 5 10 20; do
      for seed in 0 1 2; do
        runs+=("$model $blur_type $px $seed")
      done
    done
  done
done

# Select this array task's run
read -r model blur_type px seed <<< "${runs[$SLURM_ARRAY_TASK_ID]}"
limit="${LIMIT:-5000}"
echo "Run $SLURM_ARRAY_TASK_ID: $model $blur_type ${px}px seed=$seed on $limit images"

# Wulver set-up
course_dir=/course/2026/fall/ds/677/ikoutis/vs653
project_dir="$course_dir/florence2-vs-specialists-motion-blur"
module load CUDA
module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$course_dir/envs/project"

export DATA_DIR="$course_dir/coco_data"
export HF_HOME="$course_dir/.cache/huggingface"
cd "$project_dir"

# Full runs and test runs are saved separately; the same run always uses the same folder
if [ "$limit" = "5000" ]; then runs_dir="$course_dir/baseline_runs"; else runs_dir="$course_dir/baseline_runs_test"; fi
output_dir="$runs_dir/${model}_${blur_type}_${px}px_seed${seed}"

# The scripts need a real blur type even for clean runs (0 px means no blur)
script_type="$blur_type"
if [ "$blur_type" = "none" ]; then script_type="linear"; fi

python -u -m "src.run_${model}" \
  --output-dir "$output_dir" \
  --limit "$limit" \
  --blur-type "$script_type" \
  --blur-px "$px" \
  --seed "$seed"

echo "Finished: $output_dir"
