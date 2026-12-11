# Florence-2 vs. Specialist Models Under Motion Blur

**DS 677 Deep Learning · NJIT · Industry Application Track** · Vivek Shah (vs653) and Victor Figueredo (vrf5)

## Claim Statement

> We claim that Florence-2-base-ft's relative performance drop, (clean score − degraded score) ÷ clean score, is smaller than that of single-task models as motion blur increases, and we will test it against a BLIP-base baseline for image captioning (CIDEr, MS COCO Karpathy test split) and a DETR-ResNet-50 baseline for object detection (mAP, MS COCO val2017).

**Verdict: The claim is supported for detection, but is not supported for captioning.** At 20 pixels of motion blur, Florence-2 loses less of its detection score than the baseline DETR-ResNet-50 model under both blur types (71.8% vs. 85.0% linear, 62.3% vs. 65.9% shake), but more of its captioning score than the baseline BLIP model (37.4% vs. 23.8% linear, 21.4% vs. 9.7% shake). Every gap is at least five times the spread across 3 random seeds.

## Links

| Deliverable | Where |
|---|---|
| Final Report (PDF) | [`report/DS677_Florence2_Milestone3_Report.pdf`](report/DS677_Florence2_Milestone3_Report.pdf) |
| Video Presentation | [Presentation](https://drive.google.com/file/d/1y3ZHt8ehKWgPSjkRPc1Z7TWQi8KiF5Dp/view?usp=drive_link) |
| Presentation Slides (PPTX) | [`report/DS677_Florence2_Milestone3_Presentation.pptx`](report/DS677_Florence2_Milestone3_Presentation.pptx) |
| Demo Notebook | [`demo/demo.ipynb`](demo/demo.ipynb) |
| Report Tables | [`report/tables/tables.md`](report/tables/tables.md) |
| Wulver Job Scripts and Logs | [`experiments/wulver/`](experiments/wulver/) |
| Florence-2 failure-case analysis | [`experiments/colab/08_failure_cases.ipynb`](experiments/colab/08_failure_cases.ipynb) |
| Florence-2 label mapping and replication gap | [`report/category_mapping_notes.md`](report/category_mapping_notes.md) |

## Contents
1. [Motivation](#motivation)
2. [Models](#models)
3. [Results at a Glance](#results-at-a-glance)
4. [Methodology](#methodology)
5. [Replication Anchor](#replication-anchor)
6. [Key Findings](#key-findings)
7. [Limitations](#limitations)
8. [How to Run](#how-to-run)
9. [Repository Layout](#repository-layout)
10. [Team and Contributions](#team-and-contributions)
11. [References](#references)

## Motivation

This project's motivation comes from an internship with a nonprofit that is building an app of tools and resources for people with disabilities. One candidate feature is an **AI visual assistant**. A user with a visual impairment points their phone camera at their surroundings, the app captures a frame every few seconds, and a vision model describes the scene and the objects in it aloud.

Frames captured in this way are rarely clean. It is common for a moving camera to produce **motion blur**, and a user who cannot see the screen cannot retake a bad shot. Thus, a model for this use case is only useful to this audience if its output stays accurate under these conditions, because a confident but wrong description is worse than none.

The Florence-2 model is attractive for this application because it is a single 0.23B-parameter model that can handle image captioning, object detection, and OCR through text prompts. This project tests whether that unified model degrades more gracefully under motion blur than **specialist models built for one task each**.

## Models

| Model | Role | Parameters | Input → Output |
|---|---|---|---|
| [Florence-2-base-ft](https://huggingface.co/microsoft/Florence-2-base-ft) | Model Being Tested (Captioning and Detection) | 231M | Image + Task Prompt (`<CAPTION>` or `<OD>`) → Text. For detection, the text holds labels and location tokens on a 0–999 grid which are decoded into boxes |
| [BLIP-base](https://huggingface.co/Salesforce/blip-image-captioning-base) | Captioning Baseline | 247M | Image → Caption |
| [DETR-ResNet-50](https://huggingface.co/facebook/detr-resnet-50) | Detection Baseline | 42M | Image → 100 (class, box, confidence) Predictions |

The Florence-2 model pairs a DaViT image encoder with a transformer encoder-decoder and outputs every answer as text. Therefore, the Florence-2 model only needs a single set of weights to serve every task (image captioning and object detection). The BLIP baseline model pairs a ViT-B/16 encoder with a BERT-style caption decoder. The DETR baseline model pairs a ResNet-50 backbone with a transformer that predicts a set of boxes from 100 object queries. In the demo notebook, Steps 4 and 5 show each model's inputs and outputs in code.

## Results at a Glance

![Score kept under motion blur: Florence-2 vs. BLIP (captioning) and DETR (detection)](experiments/plots/degradation_curves.png)

*Each point is the score a model keeps, as a percentage of its own clean score, where 100% is unaffected by the blur. Each value represents the mean of 3 seeds and the error bars (±1 SD) for this plot are smaller than the markers.*

**Relative drop (%, mean ± SD over 3 seeds; negative = the score went up)**

| Task | Model | Linear 5 px | Linear 10 px | Linear 20 px | Shake 5 px | Shake 10 px | Shake 20 px |
|---|---|---|---|---|---|---|---|
| Captioning (CIDEr) | Florence-2 | 2.0 ± 0.3 | 10.9 ± 0.1 | 37.4 ± 0.5 | 1.1 ± 0.1 | 5.3 ± 0.3 | 21.4 ± 0.2 |
| Captioning (CIDEr) | BLIP-base | −5.6 ± 0.3 | 2.7 ± 0.3 | 23.8 ± 0.5 | −8.1 ± 0.7 | −3.6 ± 0.3 | 9.7 ± 0.2 |
| Detection (mAP) | Florence-2 | 31.7 ± 0.3 | 47.7 ± 0.8 | 71.8 ± 0.1 | 33.2 ± 0.2 | 44.2 ± 0.5 | 62.3 ± 0.7 |
| Detection (mAP) | DETR (matched) | 20.9 ± 0.3 | 53.2 ± 0.5 | 85.0 ± 0.6 | 12.6 ± 0.4 | 34.9 ± 0.7 | 65.9 ± 0.2 |

**Decision rule at 20 px**

| Task | Blur | Florence-2 drop | Baseline drop | Gap (points) | Seed spread | Holds |
|---|---|---|---|---|---|---|
| Captioning | Linear | 37.4% | 23.8% (BLIP) | −13.6 | 0.51 | No |
| Captioning | Shake | 21.4% | 9.7% (BLIP) | −11.8 | 0.21 | No |
| Detection | Linear | 71.8% | 85.0% (DETR) | +13.1 | 0.57 | Yes |
| Detection | Shake | 62.3% | 65.9% (DETR) | +3.6 | 0.65 | Yes |

The gap measured is the baseline drop − Florence-2 drop. Therefore, a positive gap favors Florence-2. However, in absolute terms, Florence-2 scores higher than its baseline almost everywhere ([`absolute_scores.png`](experiments/plots/absolute_scores.png)). This means that the Florence-2 model remains the stronger captioner even when it loses a larger share of its score than BLIP.

## Methodology

This project follows the project skeleton outlined in the Project Guide: one falsifiable claim, a fair baseline, a replication anchor, one controlled perturbation, and an evidence-based verdict.

| Factor | Setting |
|---|---|
| Perturbation | **Robustness Probe**: The motion blur is only applied to the test images. Additionally, no model is retrained with the blurred images. |
| Blur Types | **Linear** (the camera moves in a straight line, in a random direction) and **shake** (a smooth random camera path) |
| Blur Levels | 0, 5, 10 and 20 pixels of camera movement. Initially the levels were set to 15/30/45 px. However, a 50-image pilot showed floor effects (both detectors lost over 75% of their score at 45 px), so the levels were adjusted to 5/10/20 before the full sweep |
| Seeds | 3 (0, 1, 2). A seed sets the blur direction or path, which are fixed per (seed, image) so every model sees identically blurred pixels. |
| Captioning | COCO Karpathy test split, 5,000 images · CIDEr (BLEU-4 also reported) · 3 beams, up to 128 new tokens, float16 for both captioners |
| Detection | COCO val2017, 5,000 images · COCO mAP (AP by object size also reported) |
| Runs | 76 full-dataset runs. 38 for Florence-2 and 38 for the baselines, each 2 tasks x (1 clean + 2 blur types x 3 levels x 3 seeds) |
| Measure | Relative Drop = (clean − blurred) ÷ clean, so each model is compared with its own clean score |
| Decision Rule (Fixed before the sweep) | Per task, the claim holds if Florence-2's drop at 20 pixels of blur is smaller than the baseline's for **both** blur types. Additionally, the difference in degradation between Florence-2 and the baseline models must be more than the seed spread. |

**A fair baseline.** Both baselines were tuned before the sweep, in the direction that makes the claim harder to win:
- **BLIP:** four decoding settings were compared on 500 images. The BLIP paper's prompt "a picture of" lowered CIDEr by 12.8 points and produced garbled captions with the Hugging Face release used, so instead our BLIP instance runs with no prompt, which is its best setting.
- **DETR:** Florence-2 returns boxes without confidence scores, so every Florence-2 box is scored at 1.0. The DETR baseline model is scored the same way (**matched protocol**): the boxes it returns above a set confidence threshold are scored at 1.0. Ten different confidence thresholds were tested on the clean predictions and the best, 0.925 (30.5 mAP), is used at every level. We also report DETR's official protocol (its own scores) as a robustness check on our verdict.

**Blur implementation.** [`src/blur.py`](src/blur.py) builds each blur as a convolution kernel (either a straight line or a smooth random path of the given length). The kernel is normalized to sum to 1 and is centered so objects stay inside their ground-truth boxes. This same function is used in every experiment and in the demo.

## Replication Anchor

| Model | Metric | Published | Ours | Gap | Status |
|---|---|---|---|---|---|
| Florence-2-base-ft | CIDEr, Karpathy test | 140.0 | 140.0 | +0.0 | Reproduced |
| Florence-2-base-ft | mAP, val2017 | 41.4 | 39.9 | −1.5 | Partly Explained: No confidence scores (every box scored at 1.0). Expanding the label aliases from 3 to 9 raised mAP by only 0.02 ([notes](report/category_mapping_notes.md)) |
| DETR-ResNet-50 | mAP, val2017 | 42.0 | 42.1 | +0.1 | Reproduced (mAP50 and AP by size within 1 point) |
| BLIP-base (CapFilt-L) | CIDEr, Karpathy test | 133.3 | 106.1 | −27.2 | Explained: the Hugging Face release behaves differently from the authors' code. The same scorer reproduces Florence-2's published CIDEr exactly, thus the gap is not in our pipeline. |

Before any model was scored, the scorers were checked on inputs with known answers: human captions scored against the other human captions give 89.3 CIDEr, and perfect boxes give 100 mAP. A first CIDEr run scored 10.6 because Java warnings shifted the tokenizer's output. To address this issue, we silenced the warning and added alignment checks to prevent this issue in the future.

## Key Findings

- The Florence-2 model loses about a third of its mAP at only 5 pixels (31.7% linear and 33.2% shake vs. DETR's 20.9% and 12.6%), then declines slowly. Additionally, the DETR baseline model holds up under mild blur and collapses under strong blur.
- **Small objects go first, for both models.** At 20 pixels of motion blur both lose 90–97% of the small object AP. One interesting finding was that Florence-2's advantage under strong blur comes from medium and large objects (large objects at 20 px linear: 58.1% lost vs. DETR's 77.6%). See [`size_drops.png`](experiments/plots/size_drops.png).
- **The shake detection result depends on the protocol.** With DETR's own confidence scores, DETR loses 60.2% at 20 px shake, which is 2.1 points less than Florence-2's degradation. On the other hand, the linear result holds under both scoring protocols.
- **Florence-2 describes the blur instead of the scene.** At 20 pixels of linear blur, 56.1% of Florence-2's captions mention blur ("a blurry image of"), compared with 0.06% on clean images and 15.9% of BLIP's captions at the same level of blur.
- **Florence-2 switches to labels outside COCO's 80 classes under blur.** The share of its boxes with non-COCO labels jumps from 2.0% on clean images to 45.3% (linear) and 52.0% (shake) at just 5 pixels of blur, with labels such as *land vehicle*, *human face*, and *footwear*. COCO scoring discards these boxes, which is consistent with Florence-2's larger detection drop at 5 px.
- **Florence-2 keeps the main subject but drops the details that matter.** Under 20 pixels of linear blur, captions keep the most visible object but lose people and actions: on image 483108, *"A man riding a bike down a street next to a train"* becomes *"A blurry image of a train passing by a building"*. In detection, image 171190 goes from 34 boxes (people, wine glasses, bottles) to 2. For a visual assistant, a plausible caption that leaves out a person is a serious failure. See [`08_failure_cases`](experiments/colab/08_failure_cases.ipynb).
- **BLIP's CIDEr rises under mild blur** (106.1 → 114.7 at 5 px shake). We believe this increase in performance occurs because BLIP's outputted captions get longer and more detailed (8.3 → 9.3 words), and not because garbled captions disappear (they increase, 19 → 38).

## Limitations

- The blur applied to these images is synthetic. Real camera blur also brings in noise, rolling-shutter effects, and exposure changes.
- Only one size of each model was tested. The Florence-2-large model may behave differently.
- The CIDEr performance metric rewards caption length and phrasing close to the references, so part of each captioning drop reflects style rather than understanding.
- DETR's matched threshold was chosen on the clean test images, which favors the baseline. However, the threshold is still tuned on evaluation data
- The BLIP baseline model could not be brought to its published score with the Hugging Face release used. Its relative drops are measured from the best clean score we could achieve.

## How to Run

### 1. Demo (about 5 minutes, free Colab GPU)
Open [`demo/demo.ipynb`](demo/demo.ipynb) in Colab, select **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. It downloads three COCO images (no dataset needed), runs all three models at every blur level, and loads the study's verdict from this repo.

### 2. Environment
```bash
git clone https://github.com/NJIT-DS677-Deep-Learning/florence2-vs-specialists-motion-blur.git
cd florence2-vs-specialists-motion-blur
pip install torch==2.10.0 torchvision==0.25.0   # pick the CUDA build for your machine
pip install -r requirements.txt
```
- Python 3.11 is recommended (`numpy==1.26.4` needs Python ≤ 3.12).
- **Java 11+** is required: the CIDEr tokenizer in `pycocoevalcap` is a Java program.
- `transformers==4.49.0` is pinned because Florence-2's remote model code is written for it.

### 3. Data (~11 GB unpacked)
The code reads from the folder in the `DATA_DIR` environment variable (default `/content/data`):
```
$DATA_DIR/
├── val2014/                          # images for the Karpathy test split
├── val2017/                          # detection images
├── annotations/instances_val2017.json
└── dataset_coco.json                 # Karpathy split with human captions
```
[`experiments/wulver/download_coco.sh`](experiments/wulver/download_coco.sh) downloads and checks all four parts (it runs as a batch job on Wulver, or as a plain shell script after editing `data_dir`). Notebook 01 does the same in Colab.

### 4. Single runs
Every run script takes the same options and writes `predictions.json` and `metrics.json` to `--output-dir`:
```bash
export DATA_DIR=/path/to/coco_data
python -m src.run_florence_captioning --output-dir runs/fl2_cap_linear10_s0 --blur-type linear --blur-px 10 --seed 0
python -m src.run_florence_detection  --output-dir runs/fl2_det_linear10_s0 --blur-type linear --blur-px 10 --seed 0
python -m src.run_blip_captioning     --output-dir runs/blip_linear10_s0    --blur-type linear --blur-px 10 --seed 0
python -m src.run_detr_detection      --output-dir runs/detr_linear10_s0    --blur-type linear --blur-px 10 --seed 0
```
Add `--limit 50` for a quick test. `--blur-px 0` gives the clean run. Blur levels and seeds are validated against [`src/config.py`](src/config.py).

### 5. Full sweep on Wulver (batch mode)
All 76 full runs ran as SLURM batch jobs on NJIT's Wulver cluster (`course_gpu` partition, one A100 10 GB slice per job). The scripts use our course directories and accounts; edit `course_dir` and `--account` before reusing them.
```bash
sbatch experiments/wulver/build_project_env.sh       # conda env: Python 3.11, Java 17, requirements.txt
sbatch experiments/wulver/download_coco.sh           # COCO data into the course directory
sbatch --array=0-1 --export=ALL,LIMIT=20 experiments/wulver/run_baseline_sweep.sh   # 20-image test
sbatch experiments/wulver/run_baseline_sweep.sh      # BLIP + DETR: 38-task array, 3 at a time
sbatch experiments/wulver/run_florence_sweep.sh      # Florence-2 blurred runs (array)
sbatch experiments/wulver/run_florence_clean.sh captioning   # Florence-2 clean run (also: detection)
python experiments/wulver/collect_baseline_results.py /path/to/baseline_runs   # -> baseline_full_sweep.csv
```
One array task = one (model, blur type, level, seed) configuration. Each job's log is named `<job>.<jobID>_<arrayIndex>.log`, starts with the configuration it ran and ends with its metrics and `Finished:`; the logs are in [`experiments/wulver/logs/`](experiments/wulver/logs/). The collection script lists any missing run with the array index to resubmit.

### 6. Analysis, figures and report tables (CPU only)
| Notebook | What it does |
|---|---|
| [`01_data_setup_and_smoke_test`](experiments/colab/01_data_setup_and_smoke_test.ipynb) | Download the data, check the loaders, run Florence-2 on a few images |
| [`02_scoring_harnesses`](experiments/colab/02_scoring_harnesses.ipynb) | Build and validate the CIDEr and mAP scorers on known answers |
| [`03_motion_blur`](experiments/colab/03_motion_blur.ipynb) | Build and check the blur module |
| [`04_baseline_replication`](experiments/colab/04_baseline_replication.ipynb) | Clean BLIP and DETR runs, BLIP settings test, DETR threshold sweep |
| [`05_blur_pilot`](experiments/colab/05_blur_pilot.ipynb) | 50-image pilot that fixed the blur levels |
| [`06_analysis`](experiments/colab/06_analysis.ipynb) | Relative drops, seed spread, verdict, degradation curves, object sizes, BLIP caption analysis |
| [`07_report_figures_tables`](experiments/colab/07_report_figures_tables.ipynb) | All report tables (`report/tables/`) and the blur example figure |
| [`08_failure_cases`](experiments/colab/08_failure_cases.ipynb) | Florence-2 failure diagnostics: blur language in captions, matched objects lost by size, non-COCO labels, selected failure examples |

Notebooks 06 and 07 read only the committed results in `experiments/results/`, so they reproduce every number and figure in Sections 2–5 of the report without a GPU or the dataset. Notebook 08 also runs without a GPU, but it plots summary numbers recorded from Florence-2's raw Wulver predictions. Section 8 of that notebook explains how to regenerate them from those files.

## Repository Layout

```
README.md                     # claim statement, links, how to run
requirements.txt              # pinned dependencies
report/                       # report drafts and final PDF source
├── tables/                   # 10 report tables (CSV + tables.md), generated by src/report.py
└── category_mapping_notes.md # Florence-2 label aliases and the detection replication gap
src/                          # code
├── config.py                 # data path, blur levels, seeds, shared settings
├── data.py                   # Karpathy test and val2017 loaders
├── blur.py                   # linear and shake motion blur
├── evaluate.py               # CIDEr / BLEU-4 and COCO mAP scoring
├── florence_inference.py     # Florence-2 loading and prompts
├── category_mapping.py       # Florence-2 labels -> COCO category names
├── run_florence_captioning.py, run_florence_detection.py
├── run_blip_captioning.py, run_detr_detection.py
├── analysis.py               # relative drops, verdict, plots
└── report.py                 # report tables and the blur example figure
experiments/                  # scripts, configs, results
├── colab/                    # notebooks 01-08 (setup -> analysis -> report tables -> failure cases)
├── results/                  # results.csv (clean), florence_full_sweep.csv, baseline_full_sweep.csv,
│                             # pilot_50_seed0.csv, BLIP caption samples in predictions/
├── plots/                    # degradation_curves, absolute_scores, size_drops, blur_examples
└── wulver/                   # Wulver SLURM job scripts and logs
    └── logs/                 # one log per batch job
demo/
└── demo.ipynb                # self-contained demo notebook
tests/                        # quick Florence-2 checks on a local test image
```

## Team and Contributions

| | Vivek Shah | Victor Figueredo |
|---|---|---|
| Data and evaluation | COCO loaders, CIDEr and mAP scorers and their validation | Florence-2 inference wrapper, label mapping to COCO |
| Models | BLIP and DETR baselines, fairness tests, replication | Florence-2 clean replication |
| Perturbation | Blur module, BLIP/DETR Wulver sweep (38 runs) | Florence-2 Wulver sweep, AP by object size |
| Analysis | Relative drops, verdict, degradation and size figures, report tables, demo notebook | Failure-case analysis (notebook 08): blur language, lost matches by object size, non-COCO labels, label mapping notes |
| Shared | Claim, blur pilot, report, video | |


## References

1. Xiao, B. et al. (2023). *Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks.* [arXiv:2311.06242](https://arxiv.org/abs/2311.06242)
2. Li, J., Li, D., Xiong, C. and Hoi, S. (2022). *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.* [arXiv:2201.12086](https://arxiv.org/abs/2201.12086)
3. Carion, N. et al. (2020). *End-to-End Object Detection with Transformers.* [arXiv:2005.12872](https://arxiv.org/abs/2005.12872)
4. Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context.* [arXiv:1405.0312](https://arxiv.org/abs/1405.0312)
5. Karpathy, A. and Fei-Fei, L. (2015). *Deep Visual-Semantic Alignments for Generating Image Descriptions.* [arXiv:1412.2306](https://arxiv.org/abs/1412.2306)
6. Vedantam, R., Zitnick, C. L. and Parikh, D. (2015). *CIDEr: Consensus-based Image Description Evaluation.* [arXiv:1411.5726](https://arxiv.org/abs/1411.5726)

## Acknowledgments

Experiments ran on NJIT's Wulver high-performance computing cluster. Model weights are from the Hugging Face Hub. Data is from MS COCO.