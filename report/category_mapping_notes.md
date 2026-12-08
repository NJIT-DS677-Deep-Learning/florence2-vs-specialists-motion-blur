# Florence-2 COCO Category Mapping

Florence-2 generates object labels as text, whereas COCO evaluates object detection using a fixed vocabulary of 80 categories. Some Florence-2 predictions refer to valid COCO objects using different names, so we introduced a small set of predefined aliases in `src/category_mapping.py`.

The nine aliases are:

| Florence-2 label | COCO category |
|---|---|
| computer keyboard | keyboard |
| computer mouse | mouse |
| television | tv |
| doughnut | donut |
| mobile phone | cell phone |
| coffee cup | cup |
| cattle | cow |
| taxi | car |
| ski | skis |

The evaluation normalizes labels by removing surrounding whitespace, converting them to lowercase, and applying these aliases. Labels that still do not correspond to a COCO category remain unmapped.

## Effect on Clean Detection Performance

We preserved the original evaluation results in `experiments/results/results.before_9_aliases.csv`, which used three aliases. The updated `experiments/results/results.csv` uses all nine aliases.

On the 5,000-image COCO val2017 evaluation set, clean detection mAP increased from 39.9256 to 39.9452, an improvement of approximately 0.02 mAP points. The additional aliases did not require rerunning inference; we evaluated the saved predictions with the expanded mappings.

The Florence-2 model card reports 41.4 mAP, leaving a discrepancy of approximately 1.45 points after normalization. This indicates that the additional aliases do not explain most of the replication gap.

Our evaluation assigns a constant confidence score of 1.0 to each retained prediction. Differences in evaluation settings, prediction processing, or category handling may contribute to the remaining discrepancy, but we have not isolated a definitive cause.

We retain both results files to document the effect of this evaluation change and make our replication process transparent.