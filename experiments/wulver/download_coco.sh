#!/bin/bash -l
#SBATCH --job-name=download_coco
#SBATCH --partition=course
#SBATCH --account=2026-fall-ds-677-ikoutis-vs653
#SBATCH --qos=course
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=download_coco.%j.log

# Download the COCO data (~7 GB) into the course directory. Safe to rerun: finished parts are skipped.
set -euo pipefail

data_dir=/course/2026/fall/ds/677/ikoutis/vs653/coco_data
mkdir -p "$data_dir"
cd "$data_dir"

# Download and unpack one zip, unless what it contains is already there
fetch () {
  local url="$1" marker="$2"
  if [ -e "$marker" ]; then echo "[skip] $marker"; return; fi
  wget -c -nv "$url"
  unzip -q -o "$(basename "$url")"
  rm -f "$(basename "$url")"
}

# Captioning images (Karpathy test images come from COCO 2014 val)
fetch http://images.cocodataset.org/zips/val2014.zip val2014
# Detection images and ground truth
fetch http://images.cocodataset.org/zips/val2017.zip val2017
fetch http://images.cocodataset.org/annotations/annotations_trainval2017.zip annotations/instances_val2017.json

# Karpathy split file with the human captions
if [ ! -e dataset_coco.json ]; then
  wget -c -nv https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip
  unzip -q -o caption_datasets.zip -d karpathy_tmp
  mv "$(find karpathy_tmp -name dataset_coco.json | head -1)" .
  rm -rf karpathy_tmp caption_datasets.zip
fi

# Stop with an error if anything is missing
for p in val2014 val2017 dataset_coco.json annotations/instances_val2017.json; do
  [ -e "$p" ] || { echo "MISSING: $p"; exit 1; }
done
echo "All data present in $data_dir"
du -sh "$data_dir"
