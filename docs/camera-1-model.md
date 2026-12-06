# Camera 1 person detector

`data/best.pt` is the YOLO26s checkpoint selected on December 4, 2026 for detecting people and counting them per frame on Camera 1. For this checkpoint, `predict.py` defaults to 640 × 640 square input, person class 0, confidence 0.15, built-in NMS IoU 0.70 and second-pass NMS IoU 0.25. The two NMS stages suppress overlapping detections.

## Which frames went into the model?

The fine-tune used **447 training frames** with 365 person boxes. A separate **51 validation frames** determined the checkpoint and confidence threshold. Evaluation used **320 additional frames**. The counts below are person boxes across frames, so the same person can appear more than once.

| Use | Camera 1 footage | Frames | Person boxes |
|---|---|---:|---:|
| Training | Original training split from recordings 1 and 2 | 207 | 204 |
| Training | November 14, 18:00–18:30 | 240 | 161 |
| Validation | Original validation split from recordings 1 and 2 | 51 | 141 |
| Evaluation | November 14, 18:30–19:00, after label corrections | 120 | 118 |
| Evaluation | Recording 3, uniformly sampled | 60 | 178 |
| Evaluation | Recording 3, previously reviewed | 20 | 57 |
| Evaluation | November 26, 19:00–19:30, one frame about every 15 seconds | 120 | 239 |

## Why this checkpoint and these thresholds?

Training started from the previous Camera 1 YOLO26s weights. A new AdamW run trained for 50 epochs on a Colab Tesla T4 with batch size 2, initial learning rate 0.001 and seed 42. **Epoch 43** achieved the highest validation mAP50–95 (0.5241), which measures detection quality across a range of box-overlap requirements. The trainer saved those weights as `best.pt`.

The initial sweep selected second-pass NMS IoU **0.30**. At that IoU, lowering confidence from 0.25 to **0.15** recovered eight more person boxes (120 to 128 matched) and added two false detections (18 to 20). Detection F1 rose from 86.02% to **88.58%**. The scores for `data/best.pt` on the evaluation footage below used 0.15 confidence and 0.30 second-pass NMS IoU.

The December 6 sweep on the same 51 validation frames selected second-pass NMS IoU **0.25** at confidence **0.15**. This reduced misses from 13 to 12 and false boxes from 20 to 19, raising F1 to **89.27%**. Both gains came from one frame. [Validation threshold sweep](checklist.md#validation-threshold-sweep)

## Why use it over the previous Camera 1 model?

The fine-tuned checkpoint improved detection F1 and mean absolute headcount error on all four evaluation groups. On November 26, the separate recording date, it missed **26** person boxes compared with **50** for the previous checkpoint. False detections increased from **8 to 10**. The headcount was exactly right on **105 of 120 frames**, up from **88**, and both models counted zero on all 13 empty frames.

November 14 training and evaluation footage came from adjacent halves of the same hour. Recording 3 had appeared in earlier experiments. November 26 supplied footage from a different day, but reviewers started from the fine-tuned model’s proposed boxes, which could favor it. The experiment report includes scores by group, the previous model’s settings and the annotation review history. [Full evaluation report](../experiments/camera1/EXPANDED-FINETUNE-2026-12-03.md)

## Identifying the weights

The local copy at `data/best.pt` matches `runs/camera1-expanded-finetune-20261203T005836Z/training/weights/best.pt` byte for byte. Its SHA-256 is `72090771008762e7adbe5d2d5f1c31d5136cd76cc8384bb2baba2a8a5e436344`. The training run’s `manifest.json` lists individual frames and split assignments. The later November 26 per-frame scores are in `runs/camera1-nov26-evaluation-20261204/`.
