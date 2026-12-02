# YOLO26s training comparison — completed 2026-11-20

## Decision

**Keep the previous 50-epoch YOLO26s configuration for the primary uniform
recording-3 sample.** The longer schedule wins original validation and improves
the combined 80-frame F1, but its uniform-sample recall and counting accuracy
regress. It is an alternative with fewer false detections, not a clear overall
replacement. No prediction defaults or labels were changed.

Both GPU recipes completed on November 20; results were downloaded, verified,
and confirmed on recording 3 on November 21. This closes the two-run comparison
prepared in [the crop/training follow-up](CROPS-AND-TRAINING-2026-11-18.md).

## Completed training

Run: `runs/camera1-training-comparison-20261120T103721Z/`.
[Drive outputs](https://drive.google.com/drive/folders/1Ie05oMSd2ekG74faOTLhKdVb5k9Zl7HV)
and [Colab notebook](https://colab.research.google.com/drive/11c67lTaizfHRHASr4XyEsLRlf6_0vDaN).
The comparison ran from approximately 13:37 to 14:58 Asia/Amman on November 20.
`complete.json`, both summaries, evaluated best checkpoints, and final log
confirm successful completion. Local best/last checkpoint hashes match both
recipe summaries; all 54 original-validation grid scores were independently
recomputed from saved predictions.

| Recipe | Epochs completed | Best epoch by trainer mAP50–95 | Training time |
|---|---:|---:|---:|
| Longer schedule, LR 0.001 | 110 | 80 | 42.3 minutes |
| Lower LR 0.0003 + milder augmentation | 100 | 70 | 38.2 minutes |

Both stopped after 30 epochs without improved trainer fitness. Common settings:
same pretrained YOLO26s initialization, frozen 207 train / 51 validation split,
seed 42, 640 square inputs, batch 2, FP32, AdamW, max 150 epochs. Recording 3 was
excluded from training and model/threshold selection. The second recipe used
mosaic 0.30, scale 0.25, translate 0.05, and HSV 0.01/0.40/0.20.

Actual training environment: Tesla T4, Python 3.13.16, Ultralytics 8.4.204,
Torch 2.15.0, torchvision 0.29.2, NumPy 2.5.5, OpenCV 4.11.0.86. Setup recovered
from the uv installer's HTTP 403 using an official PyPI uv wheel with verified
SHA-256. Dependencies and execution used uv. The fallback wheel uploaded to
Drive was not needed. The stopped November 18 CPU training was not restarted.

## Original validation: 51 images, 141 annotations

Each model's operating point was selected using the same fixed 18-setting grid,
maximizing F1, then recall, then lower count MAE. These are selection-set scores.
Matching uses confidence-ordered one-to-one IoU >= 0.50. All inference uses
person class, square 640, built-in NMS 0.70, plus the selected second NMS.

| Model | Confidence / second NMS | TP / FP / FN | Precision | Recall | F1 | Count MAE |
|---|---|---|---:|---:|---:|---:|
| Previous 50-epoch | 0.25 / 0.30 | 122 / 17 / 19 | 87.77% | 86.52% | 87.14% | 0.4314 |
| **Longer schedule** | **0.20 / 0.30** | **124 / 14 / 17** | **89.86%** | **87.94%** | **88.89%** | **0.4118** |
| Lower LR + mild augmentation | 0.20 / 0.50 | 128 / 23 / 13 | 84.77% | 90.78% | 87.67% | 0.3137 |

| Model | Standalone mAP50 | Standalone mAP50–95 |
|---|---:|---:|
| Previous 50-epoch | 91.02% | 52.37% |
| Longer schedule | 92.06% | 55.35% |
| Lower LR + mild augmentation | 91.97% | 58.47% |

The milder recipe has the highest AP, recall, and best counting error on original
validation, but adds more false detections at its selected operating point.
The predefined F1 ranking selects the longer schedule. Trainer and standalone
AP differ slightly because their validation execution settings differ; the
standalone evaluation above is the comparable result for all three models.

## Recording-3 confirmation

Only the frozen validation winner was evaluated, at confidence 0.20/NMS 0.30.
There was no recording-3 threshold sweep or selection of a different checkpoint.
The baseline uses the previous tuned YOLO26s at confidence 0.25/NMS 0.30.
Both use local CPU inference; CPU training was not resumed. The candidate's
local environment and source prediction hashes are saved in the summary.

| Sample / model | TP / FP / FN | Precision | Recall | F1 | Count MAE |
|---|---|---:|---:|---:|---:|
| Uniform 60 — previous | 144 / 20 / 34 | 87.80% | 80.90% | **84.21%** | **0.5667** |
| Uniform 60 — longer schedule | 141 / 19 / 37 | 88.13% | 79.21% | 83.43% | 0.6667 |
| Reviewed 20 — previous | 43 / 13 / 14 | 76.79% | 75.44% | 76.11% | 0.6500 |
| Reviewed 20 — longer schedule | 45 / 7 / 12 | 86.54% | 78.95% | **82.57%** | **0.5500** |
| Combined 80 — previous | 187 / 33 / 48 | 85.00% | 79.57% | 82.20% | **0.5875** |
| Combined 80 — longer schedule | 186 / 26 / 49 | 87.74% | 79.15% | **83.22%** | 0.6375 |

The uniform sample loses three matched people while removing one false
detection. Across all 80 frames, the model removes seven false detections and
misses one additional person. Improvements are concentrated in the reviewed
subset, so the combined score should not replace the primary uniform result.
Exact-count frames decrease from 35 to 30 on uniform and 45 to 40 combined.

All 80 before/after overlays are under the run's `comparisons/` directory.
Visual inspection of frame 043 (`f014075`) shows better foreground localization
and removal of an extra overlapping detection (TP2/FP2/FN1 -> TP3/FP0/FN0).
Frame 045 (`f014945`) shows the regression: the new model misses the left-edge
person and loses a match among the far, overlapping people (TP4 -> TP2).
The labels remain authoritative, including the intentionally excluded partial
person in frame 078. These overlays describe individual outcomes, not a claim
that every duplicate or edge case improved.

## Saved evidence and next step

Numeric results, training curves/configuration, prediction records, checksums,
selection, and confirmation are in
[`results-training-comparison-20261120/`](results-training-comparison-20261120/).
Full checkpoints, environment lockfile, runner, log, and helper copies are in
the local run directory; periodic checkpoints remain on Drive.

- Original dataset manifest SHA-256:
  `250bb16c086dbde0b80ebca90b6436e32b853ebd43f5c6da8a92fb4a5a7c54aa`.
- Pretrained initialization SHA-256:
  `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b`.
- Longer-schedule best SHA-256:
  `bd75172604f3625c17e131cd74681ad60f7602942a7f3e8fd5b64ed2994bf789`.
- Lower-LR best SHA-256:
  `9bb17f0c17ef5642073b481aea4972d32f7e80f4e787d73bb46715aed04e2449`.

Checks covered four checkpoint hashes, the source runner hash, original split
hash, 54 rescored grid configurations, all recording-3 image/label integrity,
and subgroup totals. Helpers passed Ruff; no maintained runtime code changed.

For another experiment without more annotations, a bounded ensemble of the
existing checkpoints is worth testing because the models make different errors.
Fix its recipe and select settings on original validation before any recording-3
confirmation. This is a proposed next experiment, not a measured gain. These
recordings already inform development; an untouched recording is still needed
for final generalization claims. One seed per training recipe does not establish
robustness across seeds.
