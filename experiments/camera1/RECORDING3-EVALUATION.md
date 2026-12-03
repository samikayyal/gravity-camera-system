# Camera 1 recording 3 — labeled evaluation, 2026-11-17

The two frozen candidate configurations were evaluated on the owner's CVAT
annotations for 80 frames from `camera_1_3.mp4`. No training was performed.
`last.pt` at confidence 0.40 remains a reasonable working candidate, but the
60-frame uniform sample does not establish a decisive checkpoint winner.

## Results

The primary comparison uses 60 evenly spaced frames, with 178 annotated people.
The 20 previously reviewed frames contain another 57 annotations and are reported
separately. These counts are person instances across images, not unique visitors.

| Sample | Candidate | Precision | Recall | F1 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform, 60 frames | last, confidence 0.40 | 84.57% | 76.97% | 80.59% | 137 | 25 | 41 |
| Uniform, 60 frames | best, confidence 0.25 | 82.84% | 78.65% | 80.69% | 140 | 29 | 38 |
| Reviewed, 20 frames | last, confidence 0.40 | 90.00% | 78.95% | 84.11% | 45 | 5 | 12 |
| Reviewed, 20 frames | best, confidence 0.25 | 78.95% | 78.95% | 78.95% | 45 | 12 | 12 |
| Combined, 80 frames | last, confidence 0.40 | 85.85% | 77.45% | 81.43% | 182 | 30 | 53 |
| Combined, 80 frames | best, confidence 0.25 | 81.86% | 78.72% | 80.26% | 185 | 41 | 50 |

TP/FP/FN use the repository's confidence-ordered, one-to-one IoU 0.50 matching.
An FP is an unmatched detection; an FN is an unmatched annotation. A badly
localized detection can create both, even when the detector found the person.

| Sample | Checkpoint | mAP50 | mAP50–95 |
|---|---|---:|---:|
| Uniform | last | 83.14% | 46.01% |
| Uniform | best | 83.03% | 47.33% |
| Reviewed | last | 84.86% | 44.99% |
| Reviewed | best | 83.72% | 47.84% |

mAP uses confidence floor 0.001, not the fixed operating thresholds. No combined
mAP was calculated; subgroup AP values must not be averaged into a combined AP.
On the uniform sample, last has 1.73 percentage points higher precision, while
best has 1.69 points higher recall. Their F1 differs by only 0.10 points. On all
80 images, last trades three extra misses for 11 fewer unmatched detections.

Compared with the earlier development set, the uniform-sample mAP50 is lower
(last: 88.21% to 83.14%; best: 88.91% to 83.03%). Different scene composition
and annotation choices limit direct comparison. This remains development
evaluation from one additional recording, not a production-readiness guarantee.

## Annotation and dataset verification

- Image archive at `data/recordings/camera-01/camera_1_3/frames/camera_1_2_3_frames.zip`.
- Label archive at `data/recordings/camera-01/camera_1_3/reviewed/cvat_export.zip`,
  originally downloaded as `camera_1_2_3.zip`.
- Both archives correspond to the `camera_1_3.mp4` video in the recording folder.
- All 80 inventory entries are unique and match the prepared frame manifest.
  Image hashes, dimensions, decoding, and ZIP CRC checks passed.
- All labels use class 0, `person`. All 235 boxes are finite, positive, and inside
  the image; no orphan label files or exact duplicate boxes were found.
- The export contains 79 label files. The owner explicitly confirmed the missing
  label for image 078 (`camera_1_3_078_f026099.jpg`, CVAT frame 77 if zero-based)
  is intentional. Its partial foreground person remains unannotated. An explicit
  empty label was created only in the separate evaluation dataset.
- Both candidates predict zero boxes on image 078 at their selected thresholds.
  It is a zero-annotation image, **not a genuinely empty scene**. No empty-scene
  reliability conclusion follows from it.
- Other edge-truncated people also appear unannotated in some frames. Original
  annotations were preserved. Metrics measure this export's annotation convention;
  detections of intentionally excluded people are still unmatched under the scorer.
  No ignore regions or extra ground-truth boxes were invented.
- All 80 annotation overlays were reviewed as contact sheets; image 078 and
  selected partial-person cases were also viewed individually. This is a visual
  sanity check, not independent re-annotation of every box.

Dataset files are stored under `data/datasets/camera-01/recording-3-evaluation/` with
separate uniform/reviewed lists and YAML files, original-resolution JPEGs, labels,
and a provenance manifest. The original training/validation dataset and downloaded
ZIPs were not changed. The CVAT export's `train.txt` is only its image inventory;
these images were used exclusively for evaluation.

## Error review and corrected interpretation

Side-by-side overlays were generated for every image. The six highest-ranked
error examples inspected individually were images 018, 049, 047, 007, 024, and
045. Green rectangles are annotations; orange rectangles are predictions.

- Image 024 shows duplicate/partial boxes around people despite finding all
  three annotated people.
- Image 049 shows overlapping foreground boxes, including body-part boxes,
  plus misses on distant annotated people.
- Image 047 shows a detection that does not cover the full annotated arm/body
  extent, a separate arm-like box from best, and misses in the rear/beanbag areas.
- Images 007 and 045 show sensitivity to the alignment of narrow distant boxes;
  some detections overlap the right person but fail IoU 0.50.
- Image 018 includes a detection on an unannotated edge person and a partially
  fitted box on an annotated person. Its unmatched detections are not all
  nonexistent people.

An additional geometric diagnosis of all unmatched predictions found:

| Maximum IoU with any annotation | last, 0.40 | best, 0.25 |
|---|---:|---:|
| At least 0.50: duplicate-compatible | 9 | 14 |
| 0.10 to below 0.50: localization/partial/overlap-compatible | 15 | 20 |
| Below 0.10: little annotated overlap | 6 | 7 |

These are geometric categories, not definitive semantic classifications. In
particular, low overlap can be a real, intentionally unannotated person. Matching
counts from this diagnostic were cross-checked against `evaluate.match_counts`
for every image and both candidates.

**Correction to the preliminary 2026-11-15 visual review:** the owner annotated
people in the elevated rear area above the red padding. The earlier blanket
description of detections there as rear-wall false alarms was too confident.
Those detections must be evaluated against the annotations, not automatically
removed as background. Do not mask that area on the basis of the earlier review.

## Recommendation

Keep last at 0.40 as the working candidate if reducing extra detections matters
more than the small recall difference. Keep best at 0.25 as the alternative when
misses are more costly. Neither is established as reliable occupancy counting.

The next focused experiment should investigate duplicate/partial-box suppression
and whether higher inference resolution improves small-person localization,
measuring both accuracy and runtime on development data. Do not simply raise
confidence: that can worsen existing misses. No such setting change has been
made by this evaluation.

Before a final acceptance test, define consistent treatment of edge-truncated
people and whether the elevated rear area belongs to the eventual occupancy
region. Use explicit region/ignore rules if the target differs from all annotated
people. Reserve another recording for final testing after those choices and
inference settings are frozen. The current recording has informed development.

## Reproduction and artifacts

One-off helper (local/ignored): `.scratch/evaluate_recording3.py`.

```powershell
uv run .scratch/evaluate_recording3.py prepare
uv run .scratch/evaluate_recording3.py evaluate
uv run .scratch/analyze_recording3.py
```

Preparation rejects an existing dataset; use fresh paths for a new run. Outputs
for this completed run are under `runs/camera1-recording3-evaluation-20261117/`:
`summary.json`, per-model predictions/summaries, `evaluation.log`,
`annotation-review/`, `comparisons/`, `error-ranking.json`, and
`error-diagnostics.json`. Numeric results and archive provenance are also retained
in `experiments/camera1/results-recording3/`.

Settings match the earlier comparison: CPU FP32, batch 1, workers 0, 640-pixel
square input (`rect=False`), IoU setting 0.7, max_det 300, person class only,
augment disabled, seed 42, deterministic validation, quantize 32. Ultralytics
8.4.204 and Torch 2.15.0+cpu. Fixed-threshold predictions were produced with a
0.25 floor and last's predictions filtered at 0.40. These are comparisons of
checkpoint-plus-threshold configurations, not checkpoint-only effects.

No new warmed-up latency benchmark was performed. Validator timings in the log
are not end-to-end video throughput. Model and dataset hashes are recorded in
the saved numeric artifacts. Private images and checkpoints remain local.
