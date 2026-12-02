# Camera 1 checkpoint evaluation — 2026-11-15

> Follow-up correction, 2026-11-17: the labeled recording-3 evaluation is in
> [RECORDING3-EVALUATION.md](RECORDING3-EVALUATION.md). The owner annotated people
> in the elevated rear area above the red padding. The preliminary description
> below of detections there as wall false alarms was too confident and is
> superseded by the labeled analysis. Do not use it to exclude that area.

Both 50-epoch-run checkpoints were evaluated again on the frozen 51-image
development validation set (141 annotated people, 16 empty images). Dataset
integrity verification passed inside `evaluate.py`. The final checkpoint exactly
reproduced the prior accuracy metrics and fixed-threshold counts.

## Checkpoint comparison

| Metric | `last.pt` | `best.pt` |
|---|---:|---:|
| mAP50 | 88.21% | 88.91% |
| mAP50–95 | 51.67% | 51.79% |
| Precision, confidence 0.25 | 65.79% | 80.41% |
| Recall, confidence 0.25 | 88.65% | 84.40% |
| True positives | 125 | 119 |
| Unmatched detections | 65 | 29 |
| Misses | 16 | 22 |
| Empty frames with false positives | 0/16 | 0/16 |
| Mean loaded-image latency | 198.56 ms | 216.83 ms |
| Median loaded-image latency | 193.85 ms | 182.51 ms |
| p95 loaded-image latency | 258.17 ms | 400.53 ms |

Fixed-threshold matching uses confidence-ordered, one-to-one IoU 0.50 matching.
Unmatched detections include duplicate and poorly localized boxes. mAP uses a
0.001 confidence floor; it does not mean 88–89% of people are detected correctly
at every operating threshold. The saved pretrained baseline has mAP50 8.85% and
mAP50–95 5.15%; it was not rerun today.

Both runs used CPU FP32, batch 1, square 640-pixel input, IoU setting 0.7,
max_det 300, person class only, and Ultralytics 8.4.204 / Torch 2.15.0+cpu.
Timing follows five warmups and excludes video decoding and rendering. These
single sequential runs measured approximately 4.6–5.0 FPS; variable system load
and the reversed median ordering preclude a checkpoint speed ranking.

### Exploratory threshold comparison

Saved predictions were filtered and rematched; no inference settings were changed.

| Checkpoint | Confidence | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| last | 0.25 | 125 | 65 | 16 | 65.79% | 88.65% |
| last | 0.40 | 119 | 24 | 22 | 83.22% | 84.40% |
| last | 0.50 | 106 | 16 | 35 | 86.89% | 75.18% |
| best | 0.25 | 119 | 29 | 22 | 80.41% | 84.40% |
| best | 0.40 | 105 | 13 | 36 | 88.98% | 74.47% |
| best | 0.50 | 88 | 7 | 53 | 92.63% | 62.41% |

The slightly higher mAP of `best.pt` does not establish superiority at every
threshold. On this development set, `last.pt` at 0.40 has the same recall and
five fewer unmatched detections than `best.pt` at 0.25. Keep checkpoint and
threshold selection distinct; these are development comparisons, not independent
test scores.

## New recording: visual review

The owner confirmed `data/camera_1_3.mp4` for inclusion as a fresh recording.
Its duration is 1,070.724 seconds (17:50.7), approximately 25 FPS. Review used the
previously evaluated `last.pt`, with 640-pixel square input and confidence 0.25,
then filtered the same outputs at 0.40 for side-by-side comparisons.

Sampling was fixed before inference: 20 equally spaced stills across the full
recording, plus three eight-second excerpts beginning at 107.0724, 535.3620,
and 910.1154 seconds. Excerpts sample at 5 FPS, preserve elapsed-time pacing
within each excerpt, jump between excerpts, and omit audio. This is partial
coverage, not a frame-by-frame review of the complete recording. No ground-truth
annotations were available; there is no new-video precision, recall, or mAP.
`best.pt` was evaluated on labeled validation only, not on this new recording.

Visual inspection of all 20 sampled stills shows:

- Foreground and more distant people are often detected, including several
  simultaneous people, with useful boxes around upright people.
- Rear-wall false detections recur above the red padding, including multiple
  adjacent narrow boxes. At 225.2 seconds, one survives confidence 0.40.
- At 225.2 seconds, raising confidence to 0.40 removes a real visible person
  near the beanbags whose detection confidence is 0.33.
- At 563.0 seconds, multiple overlapping boxes around a foreground person
  survive both thresholds. Thresholding alone does not solve duplicates.
- Partial visibility and unusual poses remain challenging; box counts must
  not be interpreted as unique people or reliable occupancy.

Recommendation: retain `last.pt` at 0.40 as a candidate for a labeled follow-up,
with `best.pt` at 0.25 as a comparison. Annotate representative intervals from
this recording, including rear-wall false alarms, edge truncation, jumping,
overlap, and empty periods. Because this footage has now informed development,
reserve another untouched recording for final generalization assessment.
Investigate duplicate suppression before integrating occupancy counting.
No checkpoint, prediction default, training data, or maintained inference code
was changed by this evaluation.

## Reproduction and local artifacts

```powershell
uv run evaluate.py --device cpu --model runs/camera1-local50/training/weights/last.pt --output runs/camera1-eval-20261115-last --compare runs/camera1-local50-baseline
uv run evaluate.py --device cpu --model runs/camera1-local50/training/weights/best.pt --output runs/camera1-eval-20261115-best --compare runs/camera1-eval-20261115-last
```

These directories already exist; use new output names for reruns.

- `runs/camera1-eval-20261115-last/`: summary, predictions, validation comparisons.
- `runs/camera1-eval-20261115-best/`: summary, predictions, checkpoint comparisons,
  and `threshold-comparison.json`.
- `runs/camera1-video-review-20261115/`: provenance/settings summary, predictions,
  20 paired stills, two contact sheets, `sampled-excerpts.mp4`, and browser-friendly
  H.264 `review.mp4`.
- One-off video review helper: `.scratch/evaluate_video_20261115.py`.

SHA-256 provenance:

- Manifest: `250bb16c086dbde0b80ebca90b6436e32b853ebd43f5c6da8a92fb4a5a7c54aa`
- Last checkpoint: `6004036105fce83d9252e07d3053b8744d7f25fd85b16dd97550fa08071b46a3`
- Best checkpoint: `2324faa4d91124bdfcb3603aa4fdb71966a13f18d05fa78dc9d66d0944992108`
- New video: `21694db6c8feeb70f2f3506f574ada47d34d57a92adae701e07d3ceb5df295f1`

Video, image, and model artifacts remain local and ignored by Git.
