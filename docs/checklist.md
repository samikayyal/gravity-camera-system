# Camera 1 person detection checklist

**Current settings.** Use `data/best.pt` at confidence 0.15 and second-pass NMS IoU 0.25. `predict.py` applies these settings automatically for this checkpoint, with 640 × 640 input and built-in NMS IoU 0.70. [Model details](camera-1-model.md) · [Validation threshold sweep](#validation-threshold-sweep)

## Standard Camera 1 video evaluation

Always include the same **three-minute Camera 1 clip** in video evaluations of detection, tracking, and headcount. Use November 26, 2026, 19:24–19:27, zero-based frames 36,000 through 40,499 of the 19:00–19:30 recording, at native 25 fps. Start trackers fresh at frame 36,000 and keep them running through the last frame. Use this repeatable check alongside the broader evaluation sets. [Play the local source clip](../data/recordings/camera-01/camera_1_20261126_1900-1930/evaluation-clips/camera1-nov26-1924-1927.mp4)

Score headcount at the 12 reviewed frames and watch the continuous footage for missing players during jumps, after beanbag landings, while lying still, at crowd overlaps, and on the zipline. Record a timestamp for each dropout and compare the detector box with the active track for that person. ID swaps are acceptable. [Original ByteTrack experiment and three-minute follow-up](../experiments/camera1/BYTETRACK-2026-12-07.md)

## Baseline and replay results

- [x] Verify the Camera 1 YOLO26s checkpoint and original baseline settings. Reproduce the historical operating point with `--model data/best.pt --nms-iou 0.30` alongside `--video` and `--seconds`. [Prediction script](../predict.py)
- [x] Record the November 26 baseline. Across 120 frames, the detector matched 213 people, missed 26, and produced 10 false boxes. Precision was 95.52%, recall was 89.12%, and headcount was exactly right on 105 frames. Nine frames containing five or six people accounted for 12 of the 26 misses. [Evaluation report](../experiments/camera1/EXPANDED-FINETUNE-2026-12-03.md)
- [x] Replay the 20 November 26 frames with detection errors to see which misses the confidence cutoff and second NMS pass can explain. Built-in NMS stayed at 0.70 throughout. The counts below apply only to these 20 frames.

| Confidence | Second NMS IoU | Matched people | Missed people | False boxes |
|---:|---:|---:|---:|---:|
| 0.15 | 0.30 (baseline) | 42 | 26 | 10 |
| 0.15 | Off | 45 | 23 | 17 |
| 0.03 | 0.30 | 45 | 23 | 21 |
| 0.03 | Off | 52 | 16 | 49 |

### Validation threshold sweep

All 49 trials used `data/best.pt` and the original 51 validation frames with 141 person boxes. The input was 640 × 640, the model's NMS IoU was 0.70, and predictions were matched one-to-one to labels at IoU 0.50. The confidence grid spanned 0.05–0.20 and the second-pass NMS grid spanned 0.20–0.40. The baseline replay reproduced the earlier counts on every frame.

| Confidence | Second-pass NMS IoU | Missed people (change) | False boxes (change) | F1 |
|---:|---:|---:|---:|---:|
| 0.15 | 0.30 (baseline) | 13 (0) | 20 (0) | 88.58% |
| 0.15 | 0.25 | 12 (−1) | 19 (−1) | 89.27% |
| 0.10 | 0.30 | 12 (−1) | 23 (+3) | 88.05% |
| 0.10 | 0.25 | 11 (−2) | 22 (+2) | 88.74% |
| 0.05 | 0.25 | 9 (−4) | 25 (+5) | 88.59% |
| 0.05 | 0.40 | 8 (−5) | 31 (+11) | 87.21% |

The highest-F1 setting, 0.15/0.25, improved both error counts on `camera_1_2_0212.jpg`. Both settings had exact headcounts on 34 of 51 frames. The comparison used the same validation split that selected the checkpoint. [Full sweep (CSV)](../experiments/camera1/results-validation-thresholds-20261206/sweep.csv) · [Run metadata and scores](../experiments/camera1/results-validation-thresholds-20261206/summary.json)

## Recommended next experiment

- [x] **Review the 20 failure frames and three correctly detected crowded frames.** Of the 26 misses, 11 lacked a plausible box in the relaxed replay and five had poor placement. Three recovered by lowering confidence alone, three by disabling the second pass alone, and four required both changes. Seven of the eight beanbag misses still lacked a plausible box at confidence 0.03 with the second pass off. [Failure review](../experiments/camera1/NOV26-FAILURE-REVIEW.md)
- [x] **Label and import the December 3 footage.** The two windows from one session contributed 260 reviewed frames with 275 person boxes, including 134 empty frames. [Data folders](data-layout.md#inside-a-recording)
- [x] **Fine-tune once with the December 3 frames at normal frequency.** The candidate increased misses from 26 to 30 and false boxes from 10 to 18 on November 26. It recovered none of the ten known beanbag and mat misses. Keep `data/best.pt` as the reference. [December 3 retraining results](../experiments/camera1/DEC03-RETRAIN-2026-12-06.md)
- [x] **Select and oversample confirmed reclining examples.** Eight reviewed December 3 image-and-label pairs received 3× exposure. Adding two copies of each pair brought the training set from 707 to 723 entries. The original 51 validation frames stayed fixed. [Selected frames](../experiments/camera1/results-dec03-reclining-3x-20261206/selection.csv)
- [x] **Train and replay all three checkpoints on November 26.** The oversampled run started from `data/best.pt` and completed 49 epochs. At the historical operating point of 0.15 confidence and 0.30 second-pass NMS IoU, it recovered one beanbag appearance in frame 100 and neither mat appearance. The table covers all 120 diagnostic frames. [Per-checkpoint results](../experiments/camera1/results-dec03-reclining-3x-20261206/local-comparison.json)

| Checkpoint | Known reclining misses recovered | Overall missed people | False boxes |
|---|---:|---:|---:|
| Retained baseline (`data/best.pt`) | 0/10 | 26 | 10 |
| December 3, normal frequency | 0/10 | 30 | 18 |
| December 3, 3× reclining exposure | 1/10 | 22 | 26 |

**Skipped:** Labeling a separate recording and comparing the three checkpoints on it. The November 26 results above are diagnostic because the review began with baseline model suggestions.

## Other experiments, in priority order

- [x] **Tune confidence and hard NMS for `data/best.pt`.** The 49-setting sweep compared both settings on the original validation frames. [Validation threshold sweep](#validation-threshold-sweep)
- [x] **Try Soft-NMS for overlapping people.** Linear Soft-NMS recovered three people on November 26 and added four false boxes. Gaussian Soft-NMS removed one false box with the same miss count. Keep the current hard NMS settings. [Soft-NMS replay](#soft-nms-replay)
- [ ] **Test higher-resolution training or a targeted crop if distant people dominate misses.** A crop of the far part of the scene gives each person more input pixels. Retain a full-frame pass for nearby people. Earlier trials on the previous checkpoint favored 640 over 960 and 1280 at inference, and a four-crop pass recovered no net matches on Recording 3. [Resolution trials](../experiments/camera1/INFERENCE-TUNING.md) · [Crop trials](../experiments/camera1/CROPS-AND-TRAINING-2026-11-18.md)
- [ ] **Adjust training to the observed failure.** Try realistic occlusion, blur, exposure, scale changes, or more frequent sampling of difficult scenes. Evaluate learning rate and training duration separately where practical. An earlier longer schedule reduced uniform-sample recall on Recording 3 despite improving validation. [Training comparison](../experiments/camera1/TRAINING-COMPARISON-RESULTS.md)
- [ ] **Test tracking if the goal is steadier video counts.** ByteTrack can associate a weaker detection with a person visible in previous frames. Use continuous clips with crossings, entrances, and exits. Measure both brief dropouts and how long tracks persist after people leave.
- [ ] **Compare a larger detector or different architecture.** Use the same footage and splits. If small people dominate the misses, include a model that preserves finer spatial detail. Report recall, false boxes, and processing speed on the intended hardware.
- [ ] **Test multiple predictions or a second-stage verifier if latency permits.** Test-time augmentation combines predictions from transformed frames. An ensemble combines models, and weighted box fusion averages corresponding box coordinates. A verifier instead checks weak candidate boxes before accepting them. The relaxed replay recovered ten matches and added 39 false boxes, which provides a concrete test case for a verifier.
- [ ] **Address repeatable camera-specific failures.** If people are blurred or too dark, test focus, exposure, shutter speed, bitrate, or camera angle against the same type of scene. If false boxes recur in a fixed area that people cannot occupy, test a region mask and verify that it preserves detections along its boundary.

### Soft-NMS replay

Six linear overlap thresholds and seven Gaussian sigma values were scored on the original 51 validation frames. The comparison kept `data/best.pt`, 640 × 640 input, built-in NMS IoU 0.70, and confidence 0.15 before and after the second pass. The best-F1 linear setting (IoU 0.25) had 12 misses and 21 false boxes on validation. Gaussian sigma 0.10, selected with the hard baseline's cap of 19 false boxes, had 13 misses and 19 false boxes. The current hard baseline had 12 misses and 19 false boxes.

| Second pass | Missed people | False boxes | Misses on frames with 5–6 people | Exact headcounts |
|---|---:|---:|---:|---:|
| Hard NMS, IoU 0.25 | 26 | 9 | 12 | 106/120 |
| Linear Soft-NMS, IoU 0.25 | 23 | 13 | 10 | 103/120 |
| Gaussian Soft-NMS, sigma 0.10 | 26 | 8 | 12 | 107/120 |
| Off | 23 | 29 | 10 | 95/120 |

Linear Soft-NMS recovered one person each in frames 015, 098, and 102. One of the four extra false boxes overlapped an already matched annotation at IoU 0.50 or greater. Gaussian Soft-NMS removed one false box in frame 056. The historical hard NMS replay at IoU 0.30 reproduced the saved results on all 120 frames. The November 26 results are diagnostic because annotation review began with baseline model suggestions. [Full replay results](../experiments/camera1/results-soft-nms-20261206/summary.json)
