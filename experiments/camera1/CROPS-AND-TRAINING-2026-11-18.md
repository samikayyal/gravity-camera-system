# Cropped inference and controlled training — 2026-11-18

## Status

**Cropped inference completed; keep the tuned full-frame YOLO26s candidate.**
The tested crop recipe did not improve detection F1. **The CPU comparison was
stopped at the owner's request on 2026-11-18 during epoch 1, before a checkpoint
was saved.** Its training and queued confirmation processes were terminated;
logs and the completed baseline evaluation are preserved.

On 2026-11-20, the owner requested another GPU attempt. Colab connected to T4
and the owner completed Drive authorization. Setup recovered from the uv
installer's HTTP 403 using the official PyPI wheel with SHA-256 verification.
**Both recipes completed that day.** The longer schedule stopped at 110 epochs
and the lower-LR/milder-augmentation recipe at 100. Results were downloaded and
confirmed on recording 3 on November 21. See the
[completed results](TRAINING-COMPARISON-RESULTS.md): validation F1 improved, but
the selected model regressed on the primary uniform sample. Keep the previous
tuned YOLO26s configuration for that sample.

The [training-comparison notebook](https://colab.research.google.com/drive/11c67lTaizfHRHASr4XyEsLRlf6_0vDaN)
is saved in the owner's Drive. T4 was selected and Run all was attempted; the
GPU allocation error occurred before any cell executed. No paid upgrade or
alternative account was used. That describes the first Colab attempt; the
2026-11-20 attempt subsequently obtained T4 and completed both runs.

## Historical local CPU attempt — stopped

The training process and queued confirmation worker described below were stopped
on November 18, before a training checkpoint was saved. These launch details
and expected outputs are historical; neither worker is active. The completed
GPU comparison supersedes this attempt.

Run directory: `runs/camera1-training-comparison-cpu-20261118T141001Z/`.
The detached `uv` launcher PID was 28096; the Python worker PID was 34768.
PIDs are launch-time identifiers, not proof of current process health.

```powershell
uv run python -u .scratch/train_comparison_cpu_20261118.py --output runs/camera1-training-comparison-cpu-20261118T141001Z
```

This command records the invocation already launched; it rejects an existing
output directory. Do not run it again against this stopped run. The process ran
in the background without an interactive terminal window. Both recipes used
`device=cpu`; all prepared recipe settings are preserved. The baseline is also
reevaluated on CPU. Local package versions are recorded in `plan.json`; this
does not pretend to be the identical Colab software/hardware environment.

Pretrained `yolo26s.pt` was downloaded from the official Ultralytics asset release
to `runs/pretrained/` and its SHA-256 matches the earlier training initialization:
`646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b`.
The full frozen dataset integrity check and baseline checkpoint hash passed.
The CPU wrapper and shared evaluator passed compilation, formatting, and Ruff.

Progress is in `status.json` (stage, worker PID, recipe, completed epoch, and
checkpoint-save status). Each recipe writes `weights/best.pt`, `weights/last.pt`,
and `results.csv` in its own directory. `comparison.json` is updated after each
standalone evaluation; `complete.json` is written only after both recipes finish.
Errors are recorded in `status.json` with stage `failed`. Copies of runner code,
`uv.lock`, and `pyproject.toml` were saved with the run.

An automatic recording-3 confirmation worker was also launched via uv after
the owner asked to continue. Its launcher PID was 36652 and Python worker PID
36260. It was configured to wait without running inference until `complete.json` exists, then
verifies the selected checkpoint hash and recording-3 images/labels and evaluates
only the frozen winner/settings. It compares against the preceding tuned small
model's saved predictions at confidence 0.25 and NMS 0.30. There is no threshold
search or model selection on recording 3. Scoring was checked against the prior
80-frame result (TP187/FP33/FN48), and the helper passed Ruff and compilation.

Confirmation status is in `confirmation-status.json`; final numeric outputs
would have been under `recording3-confirmation/`. The helper is
`.scratch/confirm_cpu_comparison_20261118.py`, with a copy saved in the run folder.
It stops with a recorded failure if training fails or its process exits before
completion. Its logs are `.scratch/cpu-confirmation-20261118.stdout.log` and
`.scratch/cpu-confirmation-20261118.stderr.log`. Training completion alone does
not mean confirmation has finished: inspect both status files.

Logs are `.scratch/cpu-comparison-20261118T141001Z.stdout.log` and
`.scratch/cpu-comparison-20261118T141001Z.stderr.log`; launcher metadata is
`.scratch/cpu-training-launch-20261118.json`. Power settings were not changed.
The subsequent GPU winner's local recording-3 confirmation is complete and is
documented in the results report linked above.

## Cropped inference

The model was the existing small `best.pt`, SHA-256
`3f096f98cfe16b0da735544384c7f4d165fe0f217ed2ade2e0c008976b3e493c`.
Full-frame predictions were reused from the preceding local inference experiment,
with matching checkpoint and dataset-manifest hashes verified. Four crops were
anchored at the image corners, each covering 65% of image width and height
(832×468 for these 1280×720 images). Each crop was inferred at square 640,
confidence floor 0.25, built-in NMS 0.70, person only, CPU. Crop boxes were mapped
back to full-image coordinates. Boxes touching an internal crop boundary within
two pixels were excluded to reduce cut-off duplicates; image outer edges were
not subject to this exclusion. This is a predefined inference rule, not a label edit.

On the original 51 validation images only, tested full-frame thresholds were
0.25, 0.35, 0.50; crop thresholds were 0.25, 0.40, 0.55, 0.70; final merge NMS
was 0.30 or 0.50. This yields 24 crop configurations and six full-frame controls.
Selection maximized F1, then recall, then lower count MAE, preferring full-frame
only on ties. The geometry, grid, edge policy, and rank were saved before inference.

The best crop recipe selected full confidence 0.25, crop confidence 0.70, and
merge NMS 0.30. Full-frame-only at confidence 0.25/NMS0.30 remained the winner.
The selected crop recipe was still confirmed on recording 3 to report the
negative result; it was not retuned on recording 3.

| Sample | Full-frame TP / FP / FN | Full-frame F1 | Crop TP / FP / FN | Crop F1 |
|---|---|---:|---|---:|
| Original validation, 51 images | 122 / 17 / 19 | 87.14% | 122 / 19 / 19 | 86.52% |
| Recording 3 uniform, 60 images | 144 / 20 / 34 | 84.21% | 144 / 21 / 34 | 83.97% |
| Recording 3 reviewed, 20 images | 43 / 13 / 14 | 76.11% | 43 / 13 / 14 | 76.11% |
| Recording 3 combined, 80 images | 187 / 33 / 48 | 82.20% | 187 / 34 / 48 | 82.02% |

Uniform precision declines from 87.80% to 87.27%, while recall stays 80.90%.
Uniform count MAE changes from 0.5667 to 0.5500, despite the worse detection
score: an unmatched prediction can offset a missed person's count. This small
count change is not evidence of better person detection.

The highest-recall crop recipe on original validation reached 90.07% recall
(TP127/FP38/FN14), but precision fell to 76.97% and F1 to 83.01%. It was not
selected or tuned on recording 3. Raising recall alone does not meet the goal
of a better overall detector.

Visual comparison of all 80 recording-3 frames was generated. Inspected examples
were image 057 (a crop recovers one foreground match) and 039 (a crop changes a
box's extent enough to lose a match and add an unmatched detection). Aggregate
TP equality hides these different per-frame outcomes. No prediction defaults
were changed. This result applies to this crop recipe and grid, not every
possible tiled-inference strategy.

Numeric results, raw full/crop predictions, selection, ranking, and checksums:
[`results-crops-20261118/`](results-crops-20261118/). Local overlays:
`runs/crop-inference-20261118/comparisons/`. One-off runner:
`.scratch/evaluate_crops.py`; collector: `.scratch/collect_crops.py`.
Verified 30 configurations, 51 original and 80 recording-3 prediction records,
crop coordinate bounds, image/label integrity, and subgroup totals (235
recording-3 annotations). Runner passed compilation and Ruff checks.

## Prepared training comparison

Both recipes start independently from the same downloaded pretrained YOLO26s
weights and record their initial hash. They use the frozen 207 training / 51
validation split, seed 42, square 640, batch 2, FP32, AdamW, weight decay 0.0005,
final LR factor 0.01, no warmup, zero workers, and checkpoint saving to Drive.
Recording 3 is excluded. The existing 50-epoch best model is reevaluated in the
new runtime as the baseline.

| Setting | Longer schedule | Lower LR + milder augmentation |
|---|---|---|
| Epoch cap / early-stop patience | 150 / 30 | 150 / 30 |
| Initial learning rate | 0.001 | 0.0003 |
| Mosaic probability | Library default, 1.0 in prior run | 0.30 |
| Scale augmentation | Library default, 0.50 in prior run | 0.25 |
| Translation | Library default, 0.10 in prior run | 0.05 |
| HSV hue / saturation / value | Library defaults | 0.01 / 0.40 / 0.20 |
| Close mosaic | 0 | 0 |

The longer schedule changes the LR decay horizon as well as the epoch cap.
The second recipe changes learning rate and augmentation together; this tests
the combined recipe and does not isolate which individual setting causes a gain.
One seed per recipe is an initial comparison, not evidence of seed robustness.

The trainer selects each best checkpoint by its validation fitness (mAP50–95
in this version). Standalone original validation records AP and a fixed grid:
confidence 0.15/0.20/0.25/0.30/0.40/0.50, second NMS 0.30/0.50/0.70. Select the
final model/settings by F1, then recall, then lower count MAE; the historical
baseline participates and can win. Confirm that frozen selection locally on
recording 3 after training completes. Do not select checkpoints on recording 3.

The notebook reuses the previously uploaded training bundle, verifies its archive
and member hashes, and uses `uv` to manage the Python environment and run the
training script. It pins Python 3.13, Ultralytics 8.4.204, Torch 2.15.0, NumPy
2.5.5, and OpenCV 4.11.0.86; it also installs psutil and PyYAML and sets
`MPLBACKEND=Agg`. Actual resolved versions and Tesla T4 identity are recorded in
the completed GPU run's `plan.json`. The uv installer uses an explicit path to
avoid home-directory differences; the November 20 PyPI recovery replaced the
blocked installer download. The stopped CPU attempt used the local uv environment.

Local preparation:

- `.scratch/train_comparison_20261118.py`: runner; compiled and Ruff-checked.
- `.scratch/build_training_comparison_notebook.py`: notebook generator; all
  generated code cells compiled successfully.
- `.scratch/colab-training-comparison-20261118/Camera1-Training-Comparison-20261118.ipynb`:
  uploaded and verified through Drive metadata readback.
- `.scratch/colab-training-comparison-20261118/gpu-limit.png`: observed Colab error.

The November 20 run used the saved notebook with T4 and authorized Drive access.
The runner refuses CPU training and writes to a new timestamped directory under
`MyDrive/GravityCamera/camera1-training-comparison-<UTC timestamp>/`. The expected
run length is roughly 1–2 hours on T4, depending on early stopping and allocation.
Completion requires `complete.json`, both recipe summaries, evaluated best
checkpoints, and a subsequent local recording-3 comparison. All are now verified
for `camera1-training-comparison-20261120T103721Z`; no training job was restarted
for the November 21 results collection.

Existing annotations remain unchanged, including the intentionally excluded
partial person in frame 078. All footage here has informed development; final
generalization claims still require an untouched recording.
