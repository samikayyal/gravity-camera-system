# Inference tuning without additional annotations — 2026-11-18

**A stricter second suppression pass improves the existing models.** The practical
CPU candidate is nano `best.pt`, square 640 input, confidence 0.25, and explicit
NMS IoU 0.30. Small `best.pt` with the same settings gives better recall and count
error on the primary uniform sample, but regresses on the reviewed sample and is
slower on CPU. No training or annotation changes were made.

## Method and inference path

The original 51 validation images (141 annotations) selected the settings. The
grid covered confidence 0.25–0.50 in steps of 0.05 and additional NMS disabled,
0.30, 0.50, or 0.70. Both `last.pt` and `best.pt` of nano and small were compared
at 640. The best checkpoint per size was then compared at 640, 960, and 1280.
This produced 192 unique configurations. Rank order was F1, recall, lower count
MAE, then lower resolution. The finalists' 640 predictions were rerun locally
so final resolution selection did not depend on the small model's GPU cache.

Both model families selected `best.pt`, 640, confidence 0.25, additional NMS 0.30.
These settings were frozen before the recording-3 confirmation; no grid search
was conducted on recording 3. Original validation is small and repeatedly used,
so selection can overfit it. Recording 3 was also reviewed previously and remains
development evidence, not an untouched final test.

**Runtime inspection matters:** these saved checkpoints report `end2end=false`.
Instrumenting the installed Ultralytics NMS call observed `[1, 5, 8400]` raw
outputs at 640 and `end2end=false` for all three confirmation checkpoints.
They use ordinary built-in NMS at IoU 0.70. The library also has an NMS-free
end-to-end path, but these checkpoints do not take it. An initial expectation
that YOLO26 would bypass NMS was rejected by the runtime check. See
[inference-path.json](results-inference-tuning/inference-path.json).

The implemented `postprocess.py` applies a second, confidence-ordered, one-class
greedy suppression pass to the existing output. A lower-confidence box is removed
when its IoU with a retained box exceeds 0.30. This is not claimed equivalent to
rerunning built-in NMS at 0.30: the first pass may already have removed boxes.
It can remove real overlapping people and does not remove every partial-body
box. There are no region masks, containment heuristics, or label changes.

## Results

All tables below use confidence-ordered one-to-one matching at IoU 0.50. They
are fixed operating-point results; mAP was not recomputed for the second pass.
Baseline means nano `last.pt`, square 640, confidence 0.40, built-in NMS only.
Both new candidates use confidence 0.25 and additional NMS 0.30.

### Primary uniform recording-3 sample: 60 frames, 178 annotations

| Configuration | TP | FP | FN | Precision | Recall | F1 | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 137 | 25 | 41 | 84.57% | 76.97% | 80.59% | 0.800 |
| Nano best + second NMS | 136 | 16 | 42 | 89.47% | 76.40% | 82.42% | 0.667 |
| Small best + second NMS | 144 | 20 | 34 | 87.80% | 80.90% | 84.21% | 0.567 |

Nano reduces unmatched detections by nine with one extra miss. Small gains seven
matches and removes five unmatched detections relative to baseline. Mean absolute
person-count error falls by 16.7% for nano and 29.2% for small. Exact counts occur
in 26, 32, and 35 of 60 frames respectively; perfect detection matching occurs
in 21, 27, and 30 frames. Count agreement alone can hide offsetting FP and FN.

### Previously reviewed sample: 20 frames, 57 annotations

| Configuration | TP | FP | FN | Precision | Recall | F1 | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 45 | 5 | 12 | 90.00% | 78.95% | 84.11% | 0.550 |
| Nano best + second NMS | 45 | 6 | 12 | 88.24% | 78.95% | 83.33% | 0.400 |
| Small best + second NMS | 43 | 13 | 14 | 76.79% | 75.44% | 76.11% | 0.650 |

Small's regression is material. The primary-sample improvement does not establish
that it wins across difficult situations. Nano's count error improves in this
group even though detection F1 declines slightly.

### Combined 80 frames, 235 annotations

| Configuration | TP | FP | FN | Precision | Recall | F1 | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 182 | 30 | 53 | 85.85% | 77.45% | 81.43% | 0.7375 |
| Nano best + second NMS | 181 | 22 | 54 | 89.16% | 77.02% | 82.65% | 0.6000 |
| Small best + second NMS | 187 | 33 | 48 | 85.00% | 79.57% | 82.20% | 0.5875 |

Isolating the second-pass effect at the same checkpoint and confidence: nano
without it has TP185/FP41/FN50, versus TP181/FP22/FN54 with it. Small without it
has TP191/FP69/FN44, versus TP187/FP33/FN48 with it. Thus suppression removes 19
and 36 unmatched predictions respectively, at the cost of four matches each.
The baseline comparison also changes checkpoint and confidence; its entire gain
must not be attributed to NMS alone.

### Original validation and resolution trials

| Checkpoint | Input size | Selected confidence / extra NMS | TP / FP / FN | F1 |
|---|---:|---|---|---:|
| Nano best | 640 | 0.25 / 0.30 | 118 / 12 / 23 | 87.08% |
| Nano best | 960 | 0.25 / 0.30 | 119 / 17 / 22 | 85.92% |
| Nano best | 1280 | 0.25 / 0.30 | 104 / 40 / 37 | 72.98% |
| Small best | 640 | 0.25 / 0.30 | 122 / 17 / 19 | 87.14% |
| Small best | 960 | 0.35 / 0.50 | 101 / 22 / 40 | 76.52% |
| Small best | 1280 | 0.40 / 0.50 | 62 / 26 / 79 | 54.15% |

Larger inputs did not help within this grid. This does not rule out lower
confidence thresholds, different preprocessing, or training at higher resolution.
These weights were trained at 640, and all trials used square padding. Small's
original-validation F1 advantage over nano is only 0.06 percentage points.

## Visual review and timing

Three-panel overlays were generated for all 80 labeled frames. Inspected examples:
image 077 removes an overlapping extra foreground box; image 080 recovers the
annotated distant rear person; image 047 regresses because partial-body boxes and
poor extent remain. The overlays show green annotations and orange predictions.
These examples were selected diagnostically, not as an unbiased visual sample.

The local `runs/inference-tuning-20261118/review.mp4` compares baseline, nano, and
small in that order. It contains three predefined four-second excerpts starting
at 107.0724, 535.362, and 910.1154 seconds, sampled at 5 FPS. It is 12 seconds,
60 frames, 1920×360, H.264, with no audio. The excerpts were not selected based on
improvement. Video frames lack per-frame ground truth; visual appearance does
not add quantitative accuracy evidence.

| Configuration | CPU mean / median / p95 (ms) | Detector FPS |
|---|---|---:|
| Baseline | 183.74 / 180.64 / 209.62 | 5.44 |
| Nano best | 231.59 / 211.74 / 352.50 | 4.32 |
| Small best | 596.28 / 514.44 / 790.04 | 1.68 |

These are single sequential CPU runs of 80 loaded frames after five warmups,
including detector preprocessing and built-in postprocessing. They exclude
decode, rendering, and the additional NMS pass (applied offline for evaluation).
System load varied; nano checkpoints share an architecture and their timing
difference is not evidence of an architectural speed difference. Small is more
expensive here. No new GPU throughput or end-to-end live-camera FPS was measured.

## Use the candidates

From the repository root, the CPU recommendation is:

```powershell
uv run predict.py --video data/recordings/camera-01/camera_1_3/camera_1_3.mp4 --model runs/camera1-local50/training/weights/best.pt --seconds 30 --imgsz 640 --conf 0.25 --nms-iou 0.30 --square --no-play
```

For the larger candidate:

```powershell
uv run predict.py --video data/recordings/camera-01/camera_1_3/camera_1_3.mp4 --model runs/camera1-yolo26s-50-20261117T164505Z/training/weights/best.pt --seconds 30 --imgsz 640 --conf 0.25 --nms-iou 0.30 --square --no-play
```

Output receives a unique timestamp under `runs/predict/`. Omit `--no-play` to open
VLC. `--square` matches evaluation padding. New CLI options are opt-in; existing
bare defaults remain 1280, confidence 0.10, rectangular padding, no additional
NMS, and VLC playback. Built-in NMS is explicitly pinned to 0.70 for reproduction.

## Provenance, verification, and limits

Numeric artifacts are in [results-inference-tuning](results-inference-tuning/):
the frozen grid/selection, all 192 scores, confirmation and subgroup counts,
three sets of raw recording-3 predictions, model/data/code hashes, runtime-path
check, and visual-review metadata. Full predictions at each resolution, videos,
images, and checkpoints remain local under `runs/`. One-off orchestration scripts
are `.scratch/tune_inference.py`, `.scratch/render_inference_tuning.py`,
`.scratch/verify_inference_path.py`, and `.scratch/collect_inference_tuning.py`.

Verified image hashes, parsed labels, manifest identity, 80 records per model,
235 annotations, subgroup/combined totals, and 192 unique grid configurations.
The full suite passes 30 tests; Ruff and formatting checks pass. Two real CLI
smoke runs produced decodable two-frame videos, including confidence 1.0 with
empty detections. The comparison video decodes all 60 frames.

Labels remain authoritative and unchanged, including the intentionally excluded
partial person in frame 078. Rear-area people are real annotated people, not wall
false alarms. Unmatched predictions can reflect excluded people or localization
errors rather than nonexistent people. These metrics describe labeled person
instances and frame counts, not unique visitors or trampoline occupancy.

This is a useful measured improvement without more annotations, not production
acceptance. Tracking, additional training, pseudo-labeling, test-time augmentation,
and tiled inference were not performed. Further tuning can use the existing
development data, but stronger generalization claims require untouched footage.
