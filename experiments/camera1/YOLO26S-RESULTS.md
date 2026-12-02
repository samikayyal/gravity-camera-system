# YOLO26s results — training 2026-11-17, closeout 2026-11-18

Follow-up: [inference tuning](INFERENCE-TUNING.md) subsequently found a useful
gain from a stricter second NMS pass. It recommends nano best at 640/0.25/NMS0.30
for CPU use and retains small best with those settings as a conditional candidate.
The measurements and recommendation below describe the earlier comparison before
that additional suppression was tested.

**The larger model completed successfully but is not a clear replacement for the
current YOLO26n candidate.** It improved mAP50 on the original validation set and
the uniform recording-3 sample, while losing stricter localization accuracy on
recording 3. Its fixed-threshold trade-offs do not establish a useful overall gain.
Keep nano `last.pt` at confidence 0.40 as the working configuration for now.
This is a recommendation; no inference defaults or deployed model were changed.

## Training completion and recovery

The Colab Tesla T4 run completed exactly 50 epochs in **1,296.249 seconds
(21 minutes 36 seconds)**. Both standalone validation stages completed, and the
log ends with `COMPLETE`. The trainer selected epoch 46 as best by mAP50–95.
The actual environment was Python 3.13.16, Torch 2.15.0, Ultralytics 8.4.204,
NumPy 2.5.5, and OpenCV 4.11.0.86, with a Tesla T4.

The original 207-train / 51-validation split was preserved. Recording 3 was not
included in the training bundle. Training used 50 epochs, 640 input, batch 2,
FP32, AdamW, LR 0.001, final LR factor 0.01, seed 42, no warmup, and no early
stopping, matching the earlier nano experiment except for architecture/hardware
and runtime-environment differences. The pretrained small model had 10,009,784
parameters; the fused person-only model reports 9,465,567 parameters.

Thirteen final artifacts were downloaded using the Google Drive connector from
[the run folder](https://drive.google.com/drive/folders/1fOoLDv1L-SAqo7SMvNA2r5s2JNXfIdU4)
to `runs/camera1-yolo26s-50-20261117T164505Z/`. These include both final weights,
training/evaluation JSON, prediction records, all epoch rows, resolved training
arguments, log, pyproject, and uv lock. Periodic checkpoints remain in Drive.
The Colab session's current connection state was not changed or inspected during
this artifact-based closeout.

Both checkpoint hashes match `training-summary.json`:

- Last: `801b472b795caeae61cadce5357379c4ad3b530b1708152a2d78d310fd61e2f2`.
- Best: `3f096f98cfe16b0da735544384c7f4d165fe0f217ed2ade2e0c008976b3e493c`.

## Original validation set

| Checkpoint | mAP50 | mAP50–95 |
|---|---:|---:|
| Nano last, prior local run | 88.21% | 51.67% |
| Nano best, prior local run | 88.91% | 51.79% |
| Small last, Colab | 90.15% | 52.63% |
| Small best, Colab | 91.02% | 52.37% |

These are standalone results on the same 51-image development split. Small's
original-split results are from GPU evaluation; nano's are from CPU. Neither
this improvement nor a single training run establishes generalization or an
optimal model size. See [COLAB-YOLO26S.md](COLAB-YOLO26S.md) for the original-split
fixed-threshold counts and setup history.

## Recording 3: primary uniform sample

Both small checkpoints were evaluated locally on the same frozen 80-image
dataset used for nano. The primary group contains **60 uniformly sampled images
and 178 annotated person instances**. The other 20 reviewed images are reported
separately. This is development evaluation, not an untouched final test.

| Model/checkpoint | Confidence | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nano last | 0.25 | 76.17% | 82.58% | 79.25% | 147 | 46 | 31 |
| **Nano last (working candidate)** | **0.40** | **84.57%** | **76.97%** | **80.59%** | **137** | **25** | **41** |
| Nano best | 0.25 | 82.84% | 78.65% | 80.69% | 140 | 29 | 38 |
| Nano best | 0.40 | 89.80% | 74.16% | 81.23% | 132 | 15 | 46 |
| Small last | 0.25 | 76.19% | 80.90% | 78.47% | 144 | 45 | 34 |
| Small last | 0.40 | 86.81% | 70.22% | 77.64% | 125 | 19 | 53 |
| Small best | 0.25 | 76.44% | 82.02% | 79.13% | 146 | 45 | 32 |
| Small best | 0.40 | 88.59% | 74.16% | 80.73% | 132 | 17 | 46 |

At equal confidence 0.25, small best gains six true positives over nano best but
adds 16 unmatched detections. At confidence 0.40, the two best checkpoints have
equal recall, but small has two more unmatched detections. Relative to the
working nano-last configuration, small best at 0.40 trades five more misses for
eight fewer unmatched detections on this uniform sample.

| Checkpoint | Uniform mAP50 | Uniform mAP50–95 | Reviewed mAP50 | Reviewed mAP50–95 |
|---|---:|---:|---:|---:|
| Nano last | 83.14% | 46.01% | 84.86% | 44.99% |
| Nano best | 83.03% | 47.33% | 83.72% | 47.84% |
| Small last | 84.13% | 44.13% | 79.68% | 42.99% |
| Small best | 84.95% | 44.44% | 79.21% | 42.66% |

mAP uses a confidence floor of 0.001 and integrates across operating points;
it is not the fixed-threshold precision/recall above. Small best's uniform mAP50
is 1.81 percentage points above nano last, but mAP50–95 is 1.57 points lower.
Higher mAP50 therefore does not mean better localization across stricter IoUs.
No combined mAP was calculated and subgroup AP values were not averaged.

## Reviewed sample and combined counts

The reviewed sample contains 20 frames and 57 annotations. It includes previously
inspected cases and must not replace the primary uniform-sample comparison.

| Configuration | Reviewed TP / FP / FN | Reviewed precision / recall | Combined TP / FP / FN | Combined precision / recall |
|---|---|---|---|---|
| Nano last, 0.40 | 45 / 5 / 12 | 90.00% / 78.95% | 182 / 30 / 53 | 85.85% / 77.45% |
| Nano best, 0.25 | 45 / 12 / 12 | 78.95% / 78.95% | 185 / 41 / 50 | 81.86% / 78.72% |
| Small last, 0.40 | 41 / 11 / 16 | 78.85% / 71.93% | 166 / 30 / 69 | 84.69% / 70.64% |
| Small best, 0.25 | 45 / 24 / 12 | 65.22% / 78.95% | 191 / 69 / 44 | 73.46% / 81.28% |
| Small best, 0.40 | 42 / 12 / 15 | 77.78% / 73.68% | 174 / 29 / 61 | 85.71% / 74.04% |

Across all 80 images, small best at 0.25 finds nine more annotated instances than
the working nano configuration but adds 39 unmatched detections. At 0.40 it has
only one fewer unmatched detection and eight more misses. The expanded threshold
table is descriptive development analysis, not a new default selected for deployment.

## Visual findings and annotation limits

Three-panel overlays were generated for every image: nano last at 0.40, small last
at 0.40, and small best at 0.25. Six examples were inspected individually, selected
as the three largest regressions and three largest improvements by FP+FN relative
to nano last. Thus the visual examples are diagnostic, not an unbiased sample.

- Image 013: small best retains all four matches but produces six unmatched
  detections, including overlapping boxes and detections on excluded edge content.
- Images 055 and 036: partial/duplicate boxes increase, and box extent can cause
  a person to fail the IoU matching threshold.
- Image 080: small best detects the annotated distant rear person missed by nano.
- Image 045: small best improves coverage of an annotated foreground person.
- Image 049: small checkpoints remove several overlapping foreground detections;
  small best matches an additional distant person at its lower threshold.

Duplicates and localization errors remain variable across frames. An unmatched
prediction is not necessarily a nonexistent person, and a poor box can count as
both FP and FN. The owner's intentional exclusion of the partial person in image
078 is preserved; all four small-model checkpoint/threshold combinations emit
zero detections there. It is not a truly empty scene. Other excluded edge people
can affect the scored false positives. See [RECORDING3-EVALUATION.md](RECORDING3-EVALUATION.md)
for the annotation convention and correction of the earlier rear-wall interpretation.

## Runtime and recommendation

On the local Ryzen CPU, five warmups followed by 80 batch-1 loaded-image predictions
measured **447.71 ms mean / 415.49 ms median / 614.43 ms p95** for small last and
**569.59 / 505.79 / 917.86 ms** for small best: approximately **2.23 and 1.76 FPS**.
Timing excludes decoding and rendering. These are single sequential runs with
variable system load; identical architectures should not be ranked for speed
from this difference. Nano was not benchmarked again in the same session, and
Colab GPU timing must not be compared directly with local CPU throughput.

Retain the nano working configuration for now and preserve the small checkpoints
as experimental candidates. This experiment does not prove that a larger model
cannot help, nor does it establish overfitting; it shows that this particular
50-epoch run does not deliver a clear accuracy trade-off improvement on recording 3.
Continue with controlled localization/duplicate-suppression or resolution trials,
and use additional diverse labeled recordings if the remaining errors persist.
Keep an untouched recording for final acceptance after selecting settings.

## Reproduction and verification

One-off helpers: `.scratch/evaluate_yolo26s_recording3.py` and
`.scratch/summarize_yolo26s.py`. Run through `uv run`. Evaluation output is under
`runs/camera1-yolo26s-recording3-evaluation-20261117/` (directory named at launch),
with the log at `.scratch/yolo26s-recording3-evaluation.log`. Fresh output paths
are required for reruns. No training, labels, or maintained inference code changed.

The local comparison used the same dataset-manifest hash, annotation-archive hash,
image hashes, parsed labels, group membership, YAML configuration, evaluation
settings, and package versions as the prior nano evaluation: CPU FP32, square 640,
batch 1, workers 0, IoU setting 0.7, max_det 300, person only, no augmentation,
seed 42, deterministic validation, quantize 32. Threshold counts use the existing
confidence-ordered, one-to-one IoU 0.50 matcher. Predictions at 0.25 were filtered
for the 0.40 analysis. Prior nano predictions were reused rather than rerun.

Verified 50 sequential training epochs; final-checkpoint hashes; all 13 download
sizes and hashes; unchanged recording-3 images and labels; 80 prediction records
per checkpoint; 80 comparison images; matching subgroup/combined annotation
counts; and identical nano/small local evaluation packages and settings. Helpers
passed compilation and Ruff checks. Numeric closeout artifacts are retained in
`experiments/camera1/results-yolo26s/`. Images, weights, and full logs remain local.
