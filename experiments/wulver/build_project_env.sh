#!/bin/bash -l
#SBATCH --job-name=build_project_env
#SBATCH --partition=course
#SBATCH --account=2026-fall-ds-677-ikoutis-vs653
#SBATCH --qos=course
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=build_project_env.%j.log

# Build the project environment from requirements.txt (transformers 4.49, torch 2.10),
# so BLIP and DETR run with the same package versions as the Florence-2 runs.
# CPU-only job: building on the login node runs out of memory.
set -euo pipefail

course_dir=/course/2026/fall/ds/677/ikoutis/vs653
project_dir="$course_dir/florence2-vs-specialists-motion-blur"
env_dir="$course_dir/envs/project"

module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"

# Keep package caches out of the small home directory
export CONDA_PKGS_DIRS="$course_dir/conda_pkgs"
export PIP_CACHE_DIR="$course_dir/.cache/pip"

# Python 3.11 (numpy 1.26.4 needs <= 3.12) and Java (the CIDEr tokenizer is a Java program)
conda create -p "$env_dir" -y -c conda-forge python=3.11 openjdk=17

# Pinned Python packages, exactly as in the repo
"$env_dir/bin/pip" install -r "$project_dir/requirements.txt"

# Activation hooks: put the environment's own libraries first while it is active,
# and restore the old library path on deactivate (avoids CXXABI errors and broken system tools)
mkdir -p "$env_dir/etc/conda/activate.d" "$env_dir/etc/conda/deactivate.d"
cat > "$env_dir/etc/conda/activate.d/libstdcxx.sh" <<'HOOK'
export _OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
HOOK
cat > "$env_dir/etc/conda/deactivate.d/libstdcxx.sh" <<'HOOK'
export LD_LIBRARY_PATH="$_OLD_LD_LIBRARY_PATH"
unset _OLD_LD_LIBRARY_PATH
HOOK

# Check the key versions
conda activate "$env_dir"
python -c "import torch, transformers, numpy; print('torch', torch.__version__, '| transformers', transformers.__version__, '| numpy', numpy.__version__)"
java -version
echo "done"
