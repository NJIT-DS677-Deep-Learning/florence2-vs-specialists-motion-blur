# Combine the sweep results, compute relative drops, apply the claim's decision rule, and plot the results.

# The claim: Florence-2-base-ft's relative drop, (clean - blurred) / clean, is smaller than the single-task baseline's (BLIP for captioning, DETR for detection) as motion blur increases. Judged at the strongest blur level, for both blur types, and only where the gap is larger than the seed-to-seed spread.

import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd

from src.config import BLUR_SETTINGS, RESULTS_DIR

# Short display names for every model name used in the results files
MODEL_NAMES = {
  "microsoft/Florence-2-base-ft": "Florence-2", "Florence-2-base-ft": "Florence-2",
  "Salesforce/blip-image-captioning-base": "BLIP", "BLIP-base": "BLIP",
  "facebook/detr-resnet-50": "DETR", "DETR-ResNet-50": "DETR",
}
# The baseline for each task, and the score each model is judged on
# (DETR uses the matched protocol: like Florence-2, its boxes carry no confidence ranking)
BASELINE = {"captioning": "BLIP", "detection": "DETR"}
CLAIM_METRIC = {"Florence-2": {"captioning": "CIDEr", "detection": "mAP"}, "BLIP": {"captioning": "CIDEr"}, "DETR": {"detection": "mAP_matched"}}
# Colors from a color-blind-safe palette; every line also has its own marker shape and a text label
COLORS = {"Florence-2": "#257de0", "baseline": "#f47230"}
MARKERS = {"Florence-2": "o", "baseline": "s"}
TEXT, GRID = "#191919", "#e5e5e5"


def load_all_results(results_dir=RESULTS_DIR):
  # One table of every run: model, task, blur_type, blur_px, seed, metric, score.

  # Clean scores: Florence-2 from results.csv, BLIP and DETR from their Wulver sweep, so every model's relative drops are measured against a clean score from the same setup as its blurred runs.
  
  florence = pd.read_csv(os.path.join(results_dir, "florence_full_sweep.csv"))
  # Florence-2's sweep keeps the extra detection metrics as columns; turn each one into its own row
  extra = [m for m in ("mAP50", "AP_small", "AP_medium", "AP_large") if m in florence.columns]
  if extra:
    det = florence[florence.task == "detection"]
    wide = det.drop(columns=["metric", "score"]).melt(id_vars=["model", "task", "blur_type", "blur_px", "seed"], value_vars=extra, var_name="metric", value_name="score").dropna(subset=["score"])
    florence = pd.concat([florence, wide], ignore_index=True)
  baselines = pd.read_csv(os.path.join(results_dir, "baseline_full_sweep.csv"))

  # Florence-2 clean rows from the shared results file (blur 0, seed 0)
  clean = pd.read_csv(os.path.join(results_dir, "results.csv"))
  clean = clean[(clean.model == "Florence-2-base-ft") & (clean.blur_px == 0)].copy()
  clean["blur_type"] = "none"

  columns = ["model", "task", "blur_type", "blur_px", "seed", "metric", "score"]
  df = pd.concat([florence[columns], clean[columns], baselines[columns]], ignore_index=True)
  df["model"] = df["model"].map(MODEL_NAMES).fillna(df["model"])
  return df


def relative_drops(df):
  # Mean and seed spread of each blurred score and its relative drop (%), per model, task, metric and blur setting.
  # Each model's clean score for each metric
  clean = df[df.blur_px == 0].groupby(["model", "task", "metric"]).score.mean().rename("clean")
  blurred = df[df.blur_px > 0].join(clean, on=["model", "task", "metric"])
  blurred["drop_pct"] = (blurred["clean"] - blurred["score"]) / blurred["clean"] * 100

  # Average over seeds; the standard deviation across seeds is the "seed spread"
  return (blurred.groupby(["model", "task", "metric", "blur_type", "blur_px"]).agg(clean=("clean", "first"), score=("score", "mean"), score_sd=("score", "std"), drop_pct=("drop_pct", "mean"), drop_sd=("drop_pct", "std"), n_seeds=("seed", "nunique")).reset_index())


def claim_rows(drops):
  # Only the scores the claim is judged on (CIDEr for captioning; mAP, with DETR's matched protocol, for detection).
  keep = drops.apply(lambda r: CLAIM_METRIC.get(r.model, {}).get(r.task) == r.metric, axis=1)
  return drops[keep].copy()


def verdict(drops, level=None):
  # Apply the decision rule at the strongest blur level, for each task and blur type.

  # Holds if Florence-2's relative drop is smaller than the baseline's AND the gap is larger than the seed spread (the larger of the two models' seed standard deviations).

  level = level or max(max(levels) for levels in BLUR_SETTINGS.values())
  rows = claim_rows(drops)
  rows = rows[rows.blur_px == level]
  out = []
  for task, baseline in BASELINE.items():
    for blur_type in sorted(rows.blur_type.unique()):
      f = rows[(rows.model == "Florence-2") & (rows.task == task) & (rows.blur_type == blur_type)].iloc[0]
      b = rows[(rows.model == baseline) & (rows.task == task) & (rows.blur_type == blur_type)].iloc[0]
      gap = b.drop_pct - f.drop_pct
      spread = max(f.drop_sd, b.drop_sd)
      out.append({"task": task, "blur_type": blur_type, "blur_px": level, "baseline": baseline, "Florence-2 drop %": round(f.drop_pct, 1), "baseline drop %": round(b.drop_pct, 1), "gap (points)": round(gap, 1), "seed spread": round(spread, 2), "holds": bool(gap > 0 and gap > spread)})
  table = pd.DataFrame(out)
  # The claim holds for a task only if it holds for every blur type
  summary = table.groupby("task").holds.all().map({True: "supported", False: "not supported"})
  return table, summary


def _style(ax):
  # Recessive axes: light horizontal grid, no top or right border.
  ax.grid(axis="y", color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color("#999999")
  ax.tick_params(colors=TEXT, labelsize=9)


def plot_degradation(drops, path=None, kind="kept"):
  # 2 x 2 panels (captioning / detection by linear / shake): Florence-2 vs. its baseline as blur increases.

  # kind="kept":  score kept, as % of each model's own clean score (100% = unaffected); this is what the claim compares
  # kind="score": the raw score (CIDEr or mAP)
  # Error bars show the spread across the 3 seeds.
  
  rows = claim_rows(drops)
  blur_types = list(BLUR_SETTINGS)
  fig, axes = plt.subplots(2, len(blur_types), figsize=(10, 7.5), sharex=True, sharey="row" if kind == "score" else True)

  for r, (task, baseline) in enumerate(BASELINE.items()):
    for c, blur_type in enumerate(blur_types):
      ax = axes[r, c]
      ends = {}
      for model, role in (("Florence-2", "Florence-2"), (baseline, "baseline")):
        d = rows[(rows.model == model) & (rows.task == task) & (rows.blur_type == blur_type)].sort_values("blur_px")
        # Add the clean point (blur 0) at the start of each line
        x = [0] + d.blur_px.tolist()
        if kind == "kept":
          y = [100] + (100 - d.drop_pct).tolist()
          err = [0] + d.drop_sd.tolist()
        else:
          y = [d.clean.iloc[0]] + d.score.tolist()
          err = [0] + d.score_sd.tolist()
        ax.errorbar(x, y, yerr=err, color=COLORS[role], marker=MARKERS[role], markersize=6, linewidth=2, capsize=3, label=model, markeredgecolor="white", markeredgewidth=1)
        ends[model] = (x[-1], y[-1])
      # Direct label at the end of each line, in text color; nudged apart when the two ends are close
      (m1, (x1, y1)), (m2, (x2, y2)) = ends.items()
      nudge = 7 if abs(y1 - y2) < 0.06 * (ax.get_ylim()[1] - ax.get_ylim()[0]) else 0
      for m, (xe, ye), up in ((m1, (x1, y1), y1 >= y2), (m2, (x2, y2), y2 > y1)):
        ax.annotate(m, (xe, ye), xytext=(7, nudge if up else -nudge), textcoords="offset points", va="center", fontsize=9, color=TEXT)
      if kind == "kept":
        ax.axhline(100, color="#999999", linewidth=1, linestyle=":")
      metric = "CIDEr" if task == "captioning" else "mAP"
      ax.set_title(f"{task.capitalize()} · {blur_type} blur", fontsize=11, color=TEXT, loc="left")
      ax.set_xticks([0] + sorted({px for levels in BLUR_SETTINGS.values() for px in levels if px > 0}))
      ax.set_xlim(-1, 24)
      if c == 0:
        ax.set_ylabel("Score kept (% of clean)" if kind == "kept" else metric, color=TEXT)
      if r == 1:
        ax.set_xlabel("Motion blur (px the camera moves)", color=TEXT)
      ax.legend(frameon=False, fontsize=9, loc="lower left")
      _style(ax)

  if kind == "kept":
    axes[0, 0].set_ylim(0, 115)
  fig.suptitle("Florence-2 vs. single-task baselines under motion blur" if kind == "kept" else "Scores under motion blur", fontsize=13, color=TEXT, x=0.02, ha="left")
  fig.tight_layout()
  if path:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
  return fig


STOPWORDS = {"a", "an", "the", "of", "and", "with", "on", "in", "at", "to", "is", "are"}


def caption_stats(predictions):
  # Simple statistics of a set of captions ({image_id: caption}).

  # "garbled" flags a caption over 20 words, or one where the same word (other than a, the, of, etc.) appears 3 or more times (e.g. "bro chicken, bro chicken, bro bro").
  words = {i: re.findall(r"[a-z']+", c.lower()) for i, c in predictions.items()}
  def garbled(w):
    counts = Counter(x for x in w if x not in STOPWORDS)
    return len(w) > 20 or any(n >= 3 for n in counts.values())
  lengths = [len(w) for w in words.values()]
  vocab = Counter(x for w in words.values() for x in w)
  return {"captions": len(words), "avg words": round(sum(lengths) / len(lengths), 2), "vocabulary": len(vocab), "garbled": sum(garbled(w) for w in words.values()), "distinct captions": len(set(" ".join(w) for w in words.values()))}


SIZES = ["small", "medium", "large"]


def size_drops(drops, protocol="matched"):
  # Relative drop (%) of AP for small, medium and large objects: Florence-2 vs. DETR, by blur setting.
  name = {**{f"AP_{s}": s for s in SIZES}, **{f"AP_{s}_{protocol}": s for s in SIZES}}
  d = drops[((drops.model == "Florence-2") & drops.metric.isin([f"AP_{s}" for s in SIZES])) | ((drops.model == "DETR") & drops.metric.isin([f"AP_{s}_{protocol}" for s in SIZES]))].copy()
  d["size"] = d.metric.map(name)
  table = d.pivot_table(index=["blur_type", "blur_px"], columns=["size", "model"], values="drop_pct")
  return table.reindex(columns=pd.MultiIndex.from_product([SIZES, ["Florence-2", "DETR"]])).round(1)


def plot_size_drops(drops, path=None, protocol="matched"):
  # 2 x 3 panels (linear / shake by small / medium / large objects): AP kept as blur increases.
  table = size_drops(drops, protocol)
  blur_types = list(BLUR_SETTINGS)
  fig, axes = plt.subplots(len(blur_types), 3, figsize=(11, 6.5), sharex=True, sharey=True)
  for r, blur_type in enumerate(blur_types):
    t = table.loc[blur_type]
    for c, size in enumerate(SIZES):
      ax = axes[r, c]
      ends = {}
      for model, role in (("Florence-2", "Florence-2"), ("DETR", "baseline")):
        x = [0] + t.index.tolist()
        y = [100] + (100 - t[(size, model)]).tolist()
        ax.plot(x, y, color=COLORS[role], marker=MARKERS[role], markersize=6, linewidth=2, label=model, markeredgecolor="white", markeredgewidth=1)
        ends[model] = (x[-1], y[-1])
      (m1, (x1, y1)), (m2, (x2, y2)) = ends.items()
      nudge = 7 if abs(y1 - y2) < 8 else 0
      for m, (xe, ye), up in ((m1, (x1, y1), y1 >= y2), (m2, (x2, y2), y2 > y1)):
        ax.annotate(m, (xe, ye), xytext=(7, nudge if up else -nudge), textcoords="offset points", va="center", fontsize=9, color=TEXT)
      ax.axhline(100, color="#999999", linewidth=1, linestyle=":")
      ax.set_title(f"{size.capitalize()} objects · {blur_type} blur", fontsize=11, color=TEXT, loc="left")
      ax.set_xticks([0] + t.index.tolist())
      ax.set_xlim(-1, 27)
      ax.set_ylim(0, 110)
      if c == 0:
        ax.set_ylabel("AP kept (% of clean)", color=TEXT)
      if r == len(blur_types) - 1:
        ax.set_xlabel("Motion blur (px)", color=TEXT)
      if r == 0 and c == 0:
        ax.legend(frameon=False, fontsize=9, loc="lower left")
      _style(ax)
  fig.suptitle("Detection under motion blur, by object size", fontsize=13, color=TEXT, x=0.02, ha="left")
  fig.tight_layout()
  if path:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
  return fig
