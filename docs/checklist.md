# Camera 1 person detection checklist

**Recommended next step** — Pick distinct December 3 frames showing people lying or reclining on the beanbags and mats, then sample those frames two to three times as often in one new fine-tune. Use `data/best.pt` with the current non-maximum suppression (NMS) settings as the baseline. [December 3 retraining results](../experiments/camera1/DEC03-RETRAIN-2026-12-06.md)

## Baseline and replay results

- [x] Verify the selected Camera 1 YOLO26s checkpoint and its evaluated settings. To reproduce them in `predict.py`, supply `--model data/best.pt --imgsz 640 --square --conf 0.15 --nms-iou 0.30` alongside `--video` and `--seconds`. The script applies built-in NMS at IoU 0.70. The flag controls the second pass. [Model details](camera-1-model.md) · [Prediction script](../predict.py)
- [x] Record the November 26 baseline. Across 120 frames, the detector matched 213 people, missed 26, and produced 10 false boxes. Precision was 95.52%, recall was 89.12%, and headcount was exactly right on 105 frames. Nine frames containing five or six people accounted for 12 of the 26 misses. [Evaluation report](../experiments/camera1/EXPANDED-FINETUNE-2026-12-03.md)
- [x] Replay the 20 November 26 frames with detection errors to see which misses the confidence cutoff and second NMS pass can explain. Built-in NMS stayed at 0.70 throughout. The counts below apply only to these 20 frames.

| Confidence | Second NMS IoU | Matched people | Missed people | False boxes |
|---:|---:|---:|---:|---:|
| 0.15 | 0.30 (baseline) | 42 | 26 | 10 |
| 0.15 | Off | 45 | 23 | 17 |
| 0.03 | 0.30 | 45 | 23 | 21 |
| 0.03 | Off | 52 | 16 | 49 |

## Recommended next experiment

- [x] **Review the 20 failure frames and three correctly detected crowded frames.** Of the 26 misses, 11 lacked a plausible box in the relaxed replay and five had poor placement. Three recovered by lowering confidence alone, three by disabling the second pass alone, and four required both changes. Seven of the eight beanbag misses still lacked a plausible box at confidence 0.03 with the second pass off. [Failure review](../experiments/camera1/NOV26-FAILURE-REVIEW.md)
- [x] **Label and import the December 3 footage.** The two windows from one session contributed 260 reviewed frames with 275 person boxes, including 134 empty frames. [Data folders](data-layout.md#inside-a-recording)
- [x] **Fine-tune once with the December 3 frames at normal frequency.** The candidate increased misses from 26 to 30 and false boxes from 10 to 18 on November 26. It recovered none of the ten known beanbag and mat misses. Keep `data/best.pt` as the reference. [December 3 retraining results](../experiments/camera1/DEC03-RETRAIN-2026-12-06.md)
- [ ] **Select and oversample confirmed reclining examples.** Review the December 3 labels, choose distinct poses, locations, and degrees of occlusion, and keep a few useful frames per episode. Record the selected filenames and give their image-and-label pairs two to three times the normal sampling frequency. Include the existing general training frames in the run.
- [ ] **Reserve a separate recording for the final comparison.** Split footage by recording so neighboring frames stay together. Label the final recording without model suggestions. The November 26 review started from this model's proposed boxes, which could make omissions easier to overlook.
- [ ] **Run one oversampled fine-tune from `data/best.pt` and compare it with both existing checkpoints.** Use the current settings and keep the training budget comparable to the normal-frequency run. Replay the ten known misses on November 26 as a diagnostic. On the separate recording, report recall for reclining people, overall missed people and false boxes, precision, recall, F1, crowded recall, exact headcount, and mean absolute headcount error. Choose thresholds on validation footage if later tuning is needed.

## Other experiments, in priority order

- [ ] **Tune confidence and hard NMS after retraining.** Lower confidence admits weaker boxes. Raising the NMS overlap threshold lets more neighboring boxes survive. Compare both settings together on validation footage. On the current checkpoint, relaxing second-pass IoU from 0.30 to 0.50 at confidence 0.15 added three false boxes and recovered zero matches. [Validation sweep](../runs/camera1-expanded-finetune-20261203T005836Z/validation/evaluation.json)
- [ ] **Try Soft-NMS if the review confirms neighbor suppression.** Replace the second hard pass with a score penalty for overlapping boxes. Check whether it preserves two people standing together and how many duplicate boxes it retains around a single person.
- [ ] **Test higher-resolution training or a targeted crop if distant people dominate misses.** A crop of the far part of the scene gives each person more input pixels. Retain a full-frame pass for nearby people. Earlier trials on the previous checkpoint favored 640 over 960 and 1280 at inference, and a four-crop pass recovered no net matches on Recording 3. [Resolution trials](../experiments/camera1/INFERENCE-TUNING.md) · [Crop trials](../experiments/camera1/CROPS-AND-TRAINING-2026-11-18.md)
- [ ] **Adjust training to the observed failure.** Try realistic occlusion, blur, exposure, scale changes, or more frequent sampling of difficult scenes. Evaluate learning rate and training duration separately where practical. An earlier longer schedule reduced uniform-sample recall on Recording 3 despite improving validation. [Training comparison](../experiments/camera1/TRAINING-COMPARISON-RESULTS.md)
- [ ] **Test tracking if the goal is steadier video counts.** ByteTrack can associate a weaker detection with a person visible in previous frames. Use continuous clips with crossings, entrances, and exits. Measure both brief dropouts and how long tracks persist after people leave.
- [ ] **Compare a larger detector or different architecture.** Use the same footage and splits. If small people dominate the misses, include a model that preserves finer spatial detail. Report recall, false boxes, and processing speed on the intended hardware.
- [ ] **Test multiple predictions or a second-stage verifier if latency permits.** Test-time augmentation combines predictions from transformed frames. An ensemble combines models, and weighted box fusion averages corresponding box coordinates. A verifier instead checks weak candidate boxes before accepting them. The relaxed replay recovered ten matches and added 39 false boxes, which provides a concrete test case for a verifier.
- [ ] **Address repeatable camera-specific failures.** If people are blurred or too dark, test focus, exposure, shutter speed, bitrate, or camera angle against the same type of scene. If false boxes recur in a fixed area that people cannot occupy, test a region mask and verify that it preserves detections along its boundary.
