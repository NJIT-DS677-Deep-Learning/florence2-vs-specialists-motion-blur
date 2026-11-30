# Collect the BLIP and DETR sweep results into one CSV, in the same format as florence_full_sweep.csv.

# Run from the repo folder on Wulver:
#     python experiments/wulver/collect_baseline_results.py /course/2026/fall/ds/677/ikoutis/vs653/baseline_runs

# Also lists any run that is missing, with the array index to resubmit it.

import csv
import json
import sys
from pathlib import Path

runs_dir = Path(sys.argv[1])
out_path = Path("experiments/results/baseline_full_sweep.csv")

# The same run list, in the same order, as run_baseline_sweep.sh
runs = [("blip_captioning", "none", 0, 0), ("detr_detection", "none", 0, 0)]
for model in ("blip_captioning", "detr_detection"):
  for blur_type in ("linear", "shake"):
    for px in (5, 10, 20):
      for seed in (0, 1, 2):
        runs.append((model, blur_type, px, seed))

rows, missing = [], []
for index, (model, blur_type, px, seed) in enumerate(runs):
  metrics_file = runs_dir / f"{model}_{blur_type}_{px}px_seed{seed}" / "metrics.json"
  if not metrics_file.exists():
    missing.append(index)
    continue
  m = json.loads(metrics_file.read_text())
  base = {"model": m["model"], "blur_type": blur_type, "blur_px": px, "seed": seed, "n_images": m["n_images"]}

  if model == "blip_captioning":
    # Captioning: CIDEr and BLEU-4
    for metric in ("CIDEr", "BLEU-4"):
      rows.append({**base, "task": "captioning", "metric": metric, "score": m[metric]})
  else:
    # Detection: every metric for both protocols; "matched" is the fair comparison with Florence-2
    for protocol in ("matched", "official"):
      for metric in ("mAP", "mAP50", "AP_small", "AP_medium", "AP_large"):
        rows.append({**base, "task": "detection", "metric": f"{metric}_{protocol}", "score": m[protocol][metric]})

out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", newline="") as f:
  writer = csv.DictWriter(f, fieldnames=["model", "task", "blur_type", "blur_px", "seed", "metric", "score", "n_images"],
                          lineterminator="\n")
  writer.writeheader()
  writer.writerows(rows)

print(f"Collected {len(runs) - len(missing)} of {len(runs)} runs -> {out_path} ({len(rows)} rows)")
if missing:
  print("Missing runs. Resubmit with:")
  print(f"  sbatch --array={','.join(map(str, missing))} experiments/wulver/run_baseline_sweep.sh")
