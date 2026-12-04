# Camera 1 YOLO26s fine-tune with the November annotations

The new checkpoint improved detection F1 and mean absolute headcount error on each of the three evaluation groups. Use it as the Camera 1 candidate for the next recording. The November holdout comes from the same hour as the added training frames. Recording 3 was used in earlier experiments.

## Training and selection

The [Colab notebook](https://colab.research.google.com/drive/1WkCYE6sxOKSIyP95eMq4C2XJMrtYOrPE) started a new AdamW run from the previous 50-epoch Camera 1 best checkpoint. It completed 50 epochs on a Tesla T4 in 38 minutes 30 seconds of trainer time, with seed 42, input size 640, batch 2, and initial learning rate 0.001. Training used the original 207 training frames plus all 240 reviewed frames from 18:00–18:30 on November 14.

The trainer selected the checkpoint on the original 51 validation frames. The validation sweep selected confidence 0.15 and second-stage NMS IoU 0.30 by F1, then recall, then headcount error. The existing model used its established confidence of 0.25 and second-stage NMS IoU of 0.30. Both used built-in NMS IoU 0.70 and one-to-one matching at IoU 0.50.

## Held-out results with the original annotations

Each pair lists the existing model first and the fine-tuned model second. Headcount error is the mean absolute difference in people per frame.

| Evaluation sample | Missed people | False detections | Detection F1 | Headcount error |
|---|---:|---:|---:|---:|
| November 14, 18:30–19:00 (120 frames) | 36 → 28 | 5 → 13 | 80.57% → 81.94% | 0.275 → 0.192 |
| Recording 3, uniform (60 frames) | 34 → 24 | 20 → 21 | 84.21% → 87.25% | 0.567 → 0.483 |
| Recording 3, previously reviewed (20 frames) | 14 → 5 | 13 → 6 | 76.11% → 90.43% | 0.650 → 0.250 |

Both models kept all 57 empty November frames clear. The new model produced a false detection on the single empty recording-3 frame.

As a separate check on the weight change, rescoring the new model's saved boxes at the existing model's 0.25 confidence gave F1 of 82.73%, 88.82%, and 92.04% on the three groups respectively. This comparison used the existing operating point after the run. The primary results above use the settings selected before holdout evaluation.

## November holdout after annotation review

The owner reviewed the fine-tuned detector's 26 flagged November frames. The approved review removed one partial-person annotation from each of frames 048, 050 (left), and 081. In 094 each edge moved 30% of the distance from the original annotation to the fine-tuned prediction. In 103 the top edge moved up 26 source pixels. The revised local export is `reviewed-3dca3adce993/cvat_export.zip` under the 18:30–19:00 recording. Exactly five label files changed across 120 frames, reducing the number of annotated people from 121 to 118.

Both models were rescored using their saved predictions and original operating points. The review used the fine-tuned predictions, including for the adjustment in 094, so this is a development comparison. A new recording would provide an independent check.

| Model | Matched people | Missed people | False detections | Detection F1 | Mean absolute headcount error |
|---|---:|---:|---:|---:|---:|
| Existing | 85 | 33 | 5 | 81.73% | 0.250 |
| Fine-tuned | 94 | 24 | 12 | 83.93% | 0.167 |

Per-frame results and source checksums are in `november-rescore-3dca3adce993.json` in the local run directory.

## November 26 evaluation on a different recording

Camera 1 recorded this session from 19:00 to 19:30 on November 26. Sampling one frame about every 15 seconds yielded 120 frames with 239 reviewed person instances, including 13 empty frames. The fine-tuned model supplied 223 draft boxes for CVAT task 2811403. After review, box geometry or count differed on 67 frames. Three of the 16 frames that began without suggestions gained a person annotation. The footage was held out of training and threshold selection. Starting the review from the fine-tuned model's boxes could favor that model in this comparison.

Both checkpoints used their previously selected operating points and the same IoU 0.50 matching rule.

| Model | Matched | Missed | False detections | Precision | Recall | F1 | Exact headcount | Mean absolute headcount error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Existing | 189 | 50 | 8 | 95.94% | 79.08% | 86.70% | 88/120 | 0.383 |
| Fine-tuned | 213 | 26 | 10 | 95.52% | 89.12% | 92.21% | 105/120 | 0.167 |

Keep the fine-tuned checkpoint at confidence 0.15 for Camera 1. It matched 24 more people and gave the correct headcount on 17 more frames. Both detectors kept all 13 empty frames clear. The fine-tuned model made at least one detection error on 20 frames, including five where the total count was correct.

The reviewed export is in `data/recordings/camera-01/camera_1_20261126_1900-1930/reviewed/cvat_export.zip` (SHA-256 `0058dd8c337337e5b853618aac3a24c336af1f0aa0945ccc90ad12f7500fde44`). The local evaluation directory `runs/camera1-nov26-evaluation-20261204/` contains both models' predictions, per-frame scores, and a summary with the checkpoint and sampling-manifest hashes.

## Artifacts and verification

Run directory under both local `runs/` and the project's `GravityCamera/` Drive folder: `camera1-expanded-finetune-20261203T005836Z`. The selected weights are in `training/weights/best.pt`. The manifest, training curve, operating points, validation results, and both sets of holdout predictions are alongside the checkpoints.

- Starting checkpoint SHA-256 `3f096f98cfe16b0da735544384c7f4d165fe0f217ed2ade2e0c008976b3e493c`.
- Selected checkpoint SHA-256 `72090771008762e7adbe5d2d5f1c31d5136cd76cc8384bb2baba2a8a5e436344`.
- The downloaded artifacts matched their Drive copies. Verification checked 50 sequential epochs, an exact manifest match to the training bundle, 200 holdout predictions per detector, and independent recomputation of the reported scores from the saved boxes.
