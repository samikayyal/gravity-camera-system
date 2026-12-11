# Gravity Camera System

Person detection experiments for Gravity trampoline park. The current scope is
fine-tuning and evaluating Ultralytics YOLO26 detectors and testing tracked headcounts for Camera 1. Trampoline
occupancy, utilization analytics, dashboards, live CCTV integration, and other
camera viewpoints are later work. A detected person is not a unique visitor.

The experiment specification is tracked in [GitHub issue #1](https://github.com/samikayyal/gravity-camera-system/issues/1).
See [the experiment record](experiments/camera1/REPORT.md) for measured results and limitations.

## Run the current Camera 1 detector

With `data/best.pt`, `predict.py` defaults to 640 × 640 square input, confidence
0.15, built-in NMS IoU 0.70, and second-pass NMS IoU 0.25.
[Model details and validation results](docs/camera-1-model.md)

```powershell
uv run predict.py --video data/recordings/camera-01/camera_1_3/camera_1_3.mp4 --model data/best.pt --seconds 30 --no-play
```

Output is saved under `runs/predict/`. Omit `--no-play` to open it in VLC.

## View the tracked headcount

`uv run player_tracker.py` opens Camera 1 Recording 3. Pass `--video <path>` to review another
clip. Press **Q** to quit or **S** to save the original frame. The viewer uses `data/best.pt`
and ByteTrack with score fusion off. Each green box is an active track in the current frame.
The **Players** count is the number of those boxes.

## Earlier experiments

The [Colab follow-up](experiments/camera1/COLAB.md) was prepared but could not get
GPU capacity. The subsequent [50-epoch local run](experiments/camera1/LOCAL50.md)
completed: validation mAP50 reached **88.21%**. At confidence 0.25, it detected
125 of 141 annotated people, with 65 unmatched detections and 16 misses.
This remains development validation; a new recording is needed for testing.

Follow-up: [recording-3 evaluation](experiments/camera1/RECORDING3-EVALUATION.md)
and a [50-epoch YOLO26s Colab comparison](experiments/camera1/YOLO26S-RESULTS.md)
are complete. The larger model improves original validation mAP50 to 91.02%,
but its recording-3 results do not establish a clear replacement for the nano
working configuration. These recordings now inform development; another
untouched recording is needed for final acceptance.

[Inference tuning without new annotations](experiments/camera1/INFERENCE-TUNING.md)
now improves the primary recording-3 sample with a stricter second suppression
pass. The CPU candidate is nano `best.pt` at square 640, confidence 0.25, and
additional NMS IoU 0.30. Small with the same settings performs better on the
uniform sample but regresses on the reviewed frames and costs more CPU time.

To reproduce the earlier nano clip settings:

```powershell
uv run predict.py --video data/recordings/camera-01/camera_1_3/camera_1_3.mp4 --model runs/camera1-local50/training/weights/best.pt --seconds 30 --imgsz 640 --conf 0.25 --nms-iou 0.30 --square --no-play
```

The [crop and training follow-up](experiments/camera1/CROPS-AND-TRAINING-2026-11-18.md)
found no detection improvement from the tested overlapping-crop recipe. Colab
initially blocked GPU allocation; the local CPU attempt was stopped. Both GPU
recipes subsequently finished on November 20. The [completed training comparison](experiments/camera1/TRAINING-COMPARISON-RESULTS.md)
improves original-validation F1 to 88.89%, but the selected longer-schedule model
falls from 84.21% to 83.43% F1 on the primary recording-3 uniform sample. Keep the
previous tuned YOLO26s configuration for that sample; the new model improves
combined F1 and reduces false detections, with worse counting error.

## Setup

Use Python 3.12 and `uv`. Install the locked environment:

```powershell
uv sync --locked
```

The current Windows environment is CPU-only. Scripts select CUDA when available
and otherwise use CPU; `--device cpu` makes the choice explicit. Ultralytics
selects its CPU thread count internally; the actual count is recorded in results.
`uv.lock` is committed. Add dependencies with `uv add`, and run Python tools
through `uv run`.

## Private source files

See [data information](docs/data-info.md) for the directory tree, the
source files needed for the frozen experiment, and where to find recordings,
CVAT exports, and YOLO datasets. Keep the local pretrained weights at
`yolo26n.pt` in the repository root. The experiment scripts require that file
and record its hash.

Source videos, frames, annotation ZIPs, rendered comparisons, and checkpoints
remain local. Git contains code, the lock file, split metadata, numeric results,
and documentation. Do not force-add `data/`, `runs/`, or model weights.

## Prepare the dataset

### Browse recordings and their annotated frames

Open the recording's named folder under `data/recordings/<camera>/`. Upload
the ZIP in `frames/` to CVAT. To browse completed annotations, open
`reviewed/annotated_frames/` for green boxes or `reviewed/labels/` for YOLO
coordinates. Model suggestions have orange boxes and live under
`model_suggestions/annotated_frames/` when available.

After reviewing every frame in a CVAT task, export **Ultralytics YOLO Detection**
annotations and run the following with the recording directory and downloaded ZIP.
Images can be omitted from the export. The importer checks its frame inventory,
saves the source ZIP and creates matched labels and annotated frames. A revised
export goes into a separate `reviewed-<hash>/` folder.

```powershell
uv run import_reviewed_frames.py "data/recordings/camera-01/camera_1_20261114_1800-1830" "C:/path/to/cvat-export.zip"
```

### Rebuild the frozen training dataset

```powershell
uv run prepare_dataset.py --audit-only
uv run prepare_dataset.py
```

Preparation checks source inventories, labels, image decoding, duplicate decoded
images, and frame chronology against the videos. It reconstructs the extraction
schedule using the original scripts and actual video durations, then compares
every extracted frame with the corresponding decoded video frame. Timestamps
are reconstructed seek requests, not original extraction logs or exact capture
timestamps. Mean absolute RGB difference at 320×180 must be at most 2/255.

Both exports declare one class, `person` (ID 0). Day 2's complete image inventory
lists 250 frames but omits 165 negative label files. Preparation makes those
labels explicitly empty. Missing images, orphan labels, duplicate filenames,
nonfinite coordinates, invalid boxes, and mismatched inventories are errors.

The fixed [split configuration](experiments/camera1/split.json) uses 60-second
blocks with 30-second training exclusions around validation intervals:

| Recording | Validation intervals (seconds from start, end exclusive) |
|---|---|
| Day 1 | 120–180 |
| Day 2 | 60–120 and 600–660 |

The resulting dataset has 207 training images, 51 validation images, and 51
excluded images. Training contains 204 boxes and 137 empty frames; validation
contains 141 boxes and 16 empty frames. Block selection used only source images
and annotations and was frozen before inference. The long same-session activity
means these splits are still correlated. A later recording is needed for testing.

Output is `data/datasets/camera-01/frozen-training/`, containing matching
`images/train`, `images/val`, `labels/train`, `labels/val`, `data.yaml`, and
`manifest.json`. The YAML uses a locally generated absolute path.
[The frozen manifest](experiments/camera1/manifest.json) contains portable
source hashes, image assignments, and annotation provenance.

Identical reruns verify existing images, labels, YAML, and file inventory. A
changed source, split, corrupt output, or stale file causes an error. Use a fresh
experiment configuration directory and `--output` for a different experiment;
do not edit the frozen manifest to fit new results. Original data is never removed.

## Baseline, smoke test, and comparison

Run these sequentially to avoid resource contention:

```powershell
uv run evaluate.py --output runs/camera1-baseline
uv run train.py
uv run evaluate.py --model runs/camera1-smoke/training/weights/last.pt --output runs/camera1-smoke-evaluation --compare runs/camera1-baseline
```

Existing run directories are rejected. Use a new `--output` name when repeating
a run. The default training run is exactly three epochs, 640-pixel inputs, batch
size 2, zero DataLoader workers, seed 42, CPU fallback, FP32, and AdamW at initial
learning rate 0.001. Warmup is disabled for this short run, early stopping is
disabled, and mosaic remains enabled throughout. Other augmentation and
accumulation defaults are supplied by the locked Ultralytics version and saved
in `training/args.yaml`. A longer run requires an explicit `--epochs` argument.

Use the final epoch's `last.pt` for the smoke comparison. Ultralytics also saves
and evaluates `best.pt`, but it is not the smoke comparison checkpoint. Three
epochs verify training, checkpoint saving, evaluation, and runtime; they are not
an accuracy target or a production-readiness decision.

Evaluation records:

- Person-only precision, recall, mAP50, and mAP50–95 using Ultralytics validation
  with confidence floor 0.001. Its summary precision/recall use the F1-selected
  point, not the fixed threshold below. An explicit validator filter removes
  non-person COCO outputs without relabeling them as people.
- TP, FP, and FN at confidence 0.25 and IoU 0.50, using confidence-ordered,
  one-to-one matching. Empty-frame false positives are reported separately.
- Batch-1 FP32 prediction latency after five warmups, including preprocessing
  and postprocessing but excluding disk decoding, model loading, and rendering.
  This is detector throughput, not end-to-end video or multi-camera throughput.
- Software versions, hardware information, checkpoint and manifest hashes,
  peak process memory on Windows, numeric predictions, and nine preselected
  visual examples. Green boxes are annotations; orange boxes are predictions.

Comparisons require matching split hashes and evaluation settings. Both models
use square 640-pixel inputs, the same machine, and the same validation frames.
Do not interpret validation checkpoint/threshold selection as untouched test
performance. The future test recording should include new activity/participants,
occupied and empty intervals, small people, and partial occlusion.

## Checks

```powershell
uv run pytest -q
uv run ruff check .
uv run ruff format --check prepare_dataset.py experiment.py evaluate.py train.py predict.py postprocess.py tests
```

Tests cover label validity, archive member safety, split separation, stale/corrupt
output rejection, reproducible dataset reruns, explicit negative labels,
person-only filtering, and one-to-one error counting. Tests do not need private
footage or model weights.
