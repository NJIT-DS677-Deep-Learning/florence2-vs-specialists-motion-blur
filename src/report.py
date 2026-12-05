# Figures and tables for the report: every number is read from the results files, except the published values and the two Colab-only tests in notebook 04, which are typed in below with their sources.

import os

import matplotlib.pyplot as plt
import pandas as pd

from src.analysis import BASELINE, TEXT, claim_rows, size_drops, verdict
from src.blur import apply_blur, make_kernel
from src.config import BLUR_SETTINGS, NUM_BEAMS, RESULTS_DIR, SEEDS

# Published values: (model, metric, dataset, published score, source)
PUBLISHED = [
  ("Florence-2-base-ft", "CIDEr", "COCO Karpathy test", 140.0, "Florence-2 model card"),
  ("Florence-2-base-ft", "mAP", "COCO val2017", 41.4, "Florence-2 model card"),
  ("BLIP-base (CapFilt-L, ViT-B)", "CIDEr", "COCO Karpathy test", 133.3, "BLIP paper, Table 7"),
  ("BLIP-base (CapFilt-L, ViT-B)", "BLEU-4", "COCO Karpathy test", 39.7, "BLIP paper, Table 7"),
  ("DETR-ResNet-50", "mAP", "COCO val2017", 42.0, "DETR paper, Table 1"),
  ("DETR-ResNet-50", "mAP50", "COCO val2017", 62.4, "DETR paper, Table 1"),
  ("DETR-ResNet-50", "AP_small", "COCO val2017", 20.5, "DETR paper, Table 1"),
  ("DETR-ResNet-50", "AP_medium", "COCO val2017", 45.8, "DETR paper, Table 1"),
  ("DETR-ResNet-50", "AP_large", "COCO val2017", 61.1, "DETR paper, Table 1"),
]
# BLIP decoding settings tested on 500 Karpathy test images (notebook 04, Step 4)
BLIP_SETTINGS_TEST = [
  ("BLIP paper settings", '"a picture of"', 20, "float16", 97.5, 27.4, 6.2, 0),
  ("Paper prompt, shared length limit", '"a picture of"', 128, "float16", 97.5, 27.4, 6.3, 2),
  ("No prompt (chosen)", "none", 128, "float16", 110.3, 33.0, 8.1, 0),
  ("No prompt, full precision", "none", 128, "float32", 110.4, 33.1, 8.1, 0),
]
# DETR matched-protocol thresholds tested on the saved clean predictions (notebook 04, Step 7)
DETR_THRESHOLDS = [(0.3, 74410, 23.4), (0.5, 57591, 26.3), (0.7, 44266, 28.6), (0.8, 36965, 29.5), (0.9, 27838, 30.5), (0.925, 25098, 30.5), (0.95, 21953, 30.0), (0.97, 18645, 28.8), (0.98, 16282, 27.5), (0.99, 12707, 24.7)]


def clean_scores(results_dir=RESULTS_DIR):
  # Clean scores used everywhere in the report: Florence-2 from results.csv, BLIP and DETR from their Wulver sweep (the same runs the relative drops use).
  f = pd.read_csv(os.path.join(results_dir, "results.csv"))
  f = f[f.model == "Florence-2-base-ft"][["metric", "score"]].assign(model="Florence-2-base-ft", protocol="constant score 1.0")
  b = pd.read_csv(os.path.join(results_dir, "baseline_full_sweep.csv"))
  b = b[b.blur_px == 0].copy()
  b["model"] = b.model.map({"Salesforce/blip-image-captioning-base": "BLIP-base", "facebook/detr-resnet-50": "DETR-ResNet-50"})
  b["protocol"] = b.metric.str.extract(r"_(matched|official)$")[0].map({"matched": "matched (≥ 0.925, score 1.0)", "official": "official (own scores)"}).fillna("—")
  b["metric"] = b.metric.str.replace(r"_(matched|official)$", "", regex=True)
  f.loc[f.metric.isin(["CIDEr", "BLEU-4"]), "protocol"] = "—"
  return pd.concat([f, b[["metric", "score", "model", "protocol"]]], ignore_index=True)


def replication_table(results_dir=RESULTS_DIR):
  # Table: published vs. our clean scores (Section 3, Replication Anchor).
  ours = clean_scores(results_dir)
  ours = ours[ours.protocol.isin(["—", "constant score 1.0", "official (own scores)"])]
  rows = []
  for model, metric, dataset, published, source in PUBLISHED:
    key = model.split(" (")[0]
    score = ours[(ours.model == key) & (ours.metric == metric)].score.iloc[0]
    rows.append({"Model": model, "Metric": metric, "Dataset": dataset, "Published": published, "Ours": round(score, 1), "Gap": f"{score - published:+.1f}".replace("-0.0", "+0.0"), "Published source": source})
  return pd.DataFrame(rows)


def clean_tables(results_dir=RESULTS_DIR):
  # Tables: clean captioning and clean detection scores of all three models (Section 2, Baseline).
  s = clean_scores(results_dir)
  s["model"] = s.model.str.replace("-base-ft", "")
  cap = s[s.metric.isin(["CIDEr", "BLEU-4"])].pivot_table(index="model", columns="metric", values="score").round(1)
  cap = cap.loc[["Florence-2", "BLIP-base"], ["CIDEr", "BLEU-4"]].reset_index().rename(columns={"model": "Model"})
  det = s[~s.metric.isin(["CIDEr", "BLEU-4"])].pivot_table(index=["model", "protocol"], columns="metric", values="score").round(1)
  det = det[["mAP", "mAP50", "AP_small", "AP_medium", "AP_large"]].reindex(["Florence-2", "DETR-ResNet-50"], level=0).reset_index()
  return cap, det.rename(columns={"model": "Model", "protocol": "Box scoring"})


def blip_settings_table():
  # Table: BLIP decoding settings tested on 500 images (Section 2, fair baseline).
  return pd.DataFrame(BLIP_SETTINGS_TEST, columns=["Setting", "Prompt", "Max new tokens", "Precision", "CIDEr", "BLEU-4", "Avg words", "Captions > 20 words"])


def detr_threshold_table():
  # Table: DETR matched-protocol threshold sweep on clean images (Section 2, fair baseline).
  return pd.DataFrame(DETR_THRESHOLDS, columns=["Threshold", "Boxes kept", "Matched mAP"])


def setup_table():
  # Table: the perturbation study's fixed design (Section 4).
  levels = ", ".join(str(px) for px in BLUR_SETTINGS["linear"])
  rows = [
    ("Perturbation", "Motion blur (robustness probe), applied to the test images only"),
    ("Blur types", "linear (straight camera move, random direction); shake (smooth random path)"),
    ("Blur levels", f"{levels} px of camera movement (0 = clean); changed from 15/30/45 after the 50-image pilot"),
    ("Seeds", f"{len(SEEDS)} ({', '.join(map(str, SEEDS))}); each sets the blur direction or path, fixed per (seed, image)"),
    ("Captioning", f"Florence-2 vs BLIP-base · COCO Karpathy test (5,000 images) · CIDEr · {NUM_BEAMS} beams, up to 128 new tokens, float16"),
    ("Detection", "Florence-2 vs DETR-R50 · COCO val2017 (5,000 images) · mAP · boxes scored at 1.0 (DETR: matched protocol, threshold 0.925)"),
    ("Runs", "38 per side (2 tasks × [1 clean + 2 blur types × 3 levels × 3 seeds]) = 76 runs; the blur sweeps ran on Wulver as SLURM array jobs"),
    ("Measure", "Relative drop = (clean − blurred) ÷ clean, mean ± SD over seeds"),
    ("Decision rule", "Per task, the claim holds if Florence-2's drop at 20 px is smaller than the baseline's for both blur types, by more than the seed spread"),
  ]
  return pd.DataFrame(rows, columns=["Factor", "Setting"])


def drop_table(drops):
  # Table: relative drop (%, mean ± SD over seeds) at every blur level, Florence-2 next to its baseline (Section 4).
  rows = claim_rows(drops)
  rows["cell"] = rows.drop_pct.map("{:.1f}".format) + " ± " + rows.drop_sd.map("{:.1f}".format)
  t = rows.pivot_table(index=["task", "model"], columns=["blur_type", "blur_px"], values="cell", aggfunc="first")
  t.columns = [f"{b} {px} px" for b, px in t.columns]
  t = t.reindex(["Florence-2", "BLIP", "DETR"], level=1).dropna(how="all")
  return t.reset_index().rename(columns={"task": "Task", "model": "Model"})


def verdict_table(drops):
  # Table: the decision rule at 20 px (Section 5).
  table, summary = verdict(drops)
  table = table.rename(columns={"task": "Task", "blur_type": "Blur", "blur_px": "Level (px)", "baseline": "Baseline", "baseline drop %": "Baseline drop %", "gap (points)": "Gap (points)", "seed spread": "Seed spread", "holds": "Holds"})
  table["Holds"] = table["Holds"].map({True: "yes", False: "no"})
  table["Task verdict"] = table["Task"].map(summary)
  return table


def protocol_table(drops):
  # Table: detection drops with DETR scored both ways, to show where the verdict depends on the protocol (Section 5).
  d = drops[drops.task == "detection"]
  keep = {("Florence-2", "mAP"): "Florence-2", ("DETR", "mAP_matched"): "DETR matched", ("DETR", "mAP_official"): "DETR official"}
  d = d[d.apply(lambda r: (r.model, r.metric) in keep, axis=1)].copy()
  d["Model"] = d.apply(lambda r: keep[(r.model, r.metric)], axis=1)
  t = d.pivot_table(index=["blur_type", "blur_px"], columns="Model", values="drop_pct").round(1)
  return t[["Florence-2", "DETR matched", "DETR official"]].reset_index().rename(columns={"blur_type": "Blur", "blur_px": "Level (px)"})


def size_table(drops):
  # Table: AP lost (%) per object size, Florence-2 vs DETR matched (Section 5).
  t = size_drops(drops)
  t.columns = [f"{size} · {model}" for size, model in t.columns]
  return t.reset_index().rename(columns={"blur_type": "Blur", "blur_px": "Level (px)"})


def plot_blur_examples(image, image_id, path=None, seed=0):
  # Figure: one image at every blur type and level, plus the shake camera path behind each level.
  levels = BLUR_SETTINGS["linear"]
  fig, axes = plt.subplots(3, len(levels), figsize=(3.4 * len(levels), 8))
  for col, px in enumerate(levels):
    for row, blur_type in enumerate(BLUR_SETTINGS):
      axes[row, col].imshow(apply_blur(image, blur_type, px, seed, image_id))
      axes[row, col].set_title("clean" if px == 0 else f"{blur_type}, {px} px", fontsize=11, color=TEXT)
    if px:
      axes[2, col].imshow(make_kernel("shake", px, seed, image_id), cmap="magma")
      axes[2, col].set_title(f"shake path, {px} px", fontsize=11, color=TEXT)
  for ax in axes.flat:
    ax.axis("off")
  fig.tight_layout()
  if path:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
  return fig


def save_tables(tables, folder="report/tables"):
  # Save every table as a CSV, and all of them in one Markdown file ready to paste into the report.
  os.makedirs(folder, exist_ok=True)
  parts = ["# Report tables", "", "Generated by `src/report.py` (notebook 08). Do not edit by hand: rerun the notebook instead.", ""]
  for name, (title, table) in tables.items():
    table.to_csv(os.path.join(folder, f"{name}.csv"), index=False, lineterminator="\n")
    parts += [f"## {title}", "", table.to_markdown(index=False, disable_numparse=True), ""]
  with open(os.path.join(folder, "tables.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(parts))
  return os.path.join(folder, "tables.md")
