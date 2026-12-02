# YOLO26s Colab experiment — completed 2026-11-17

Status: **all 50 epochs and both standalone evaluations completed on a Tesla
T4**. Training took 1,296.249 seconds (21 minutes 36 seconds). The training CSV
contains exactly 50 sequential epochs, and the log ends with `COMPLETE`.
The final/best checkpoints and run metadata were downloaded locally and their
SHA-256 hashes verified against the training summary. The notebook is
<https://colab.research.google.com/drive/1Iz8gTkUesumJFjE5dLOPbyYb3rOzWD_I>.
The corresponding Drive file is `1Iz8gTkUesumJFjE5dLOPbyYb3rOzWD_I`.
The bundle was staged in My Drive as `camera1-yolo26s-colab.zip`
(`1MdVDW4FDWKENOXSzex-6YIEG-o_f_8o8`). The notebook's bundle cell was adapted to
mount Drive and read this file. Google Drive authorization is complete, and the
notebook verified the archive and all bundled file hashes. The existing
`Untitled17.ipynb` was left unchanged; the temporary T4 session first allocated to
it was disconnected to free the session slot for the prepared notebook.

The prepared notebook's `nvidia-smi` output confirmed **Tesla T4**, driver
580.82.07, CUDA 13.0, on 2026-11-17. The runner printed `GPU: Tesla T4`, verified
the 207/51 split, and showed epoch progress (`1/50`, then `2/50`). Training is
writing to `MyDrive/GravityCamera/camera1-yolo26s-50-20261117T164505Z/`; the log is
`camera1-yolo26s-50-20261117T164505Z.log`. Completion artifacts were verified in
[the Drive run folder](https://drive.google.com/drive/folders/1fOoLDv1L-SAqo7SMvNA2r5s2JNXfIdU4).
The local copy is `runs/camera1-yolo26s-50-20261117T164505Z/`. Both final weights,
training/evaluation JSON, predictions, all 50 CSV rows, resolved training arguments,
log, pyproject, and uv lock were downloaded; periodic epoch checkpoints remain
in Drive. No new training was started during result collection.

## Original validation results

Standalone evaluation on the original 51-image development set (141 annotations):

| Metric | last | best |
|---|---:|---:|
| mAP50 | 90.15% | 91.02% |
| mAP50–95 | 52.63% | 52.37% |
| Precision at confidence 0.25 | 77.22% | 77.99% |
| Recall at confidence 0.25 | 86.52% | 87.94% |
| TP / FP / FN at confidence 0.25 | 122 / 36 / 19 | 124 / 35 / 17 |
| Precision at confidence 0.40 | 84.85% | 85.07% |
| Recall at confidence 0.40 | 79.43% | 80.85% |
| TP / FP / FN at confidence 0.40 | 112 / 20 / 29 | 114 / 20 / 27 |

The best trainer mAP50–95 occurred at epoch 46. The standalone evaluation uses
different validation conditions from the trainer, so `best.pt` does not have to
win every standalone metric. Nano best previously achieved 88.91% mAP50 and
51.79% mAP50–95 on this split. This comparison alone does not establish better
generalization; recording-3 results are recorded separately after local evaluation.

Verified SHA-256 hashes:

- Last: `801b472b795caeae61cadce5357379c4ad3b530b1708152a2d78d310fd61e2f2`.
- Best: `3f096f98cfe16b0da735544384c7f4d165fe0f217ed2ade2e0c008976b3e493c`.

The pretrained model had 10,009,784 parameters before adapting its class head.
The actual Colab Python was 3.13.16; PyTorch was 2.15.0, Ultralytics 8.4.204,
NumPy 2.5.5, OpenCV 4.11.0.86, and CUDA was available. These values come from
`request.json`; environment setup intentions are not evidence of runtime versions.

The runtime environment needed two fixes beyond the initial setup: pin
`opencv-python==4.11.0.86` for Linux and add `PyYAML` for the bundled runner. The
training subprocess also sets `MPLBACKEND=Agg` because Colab's inherited inline
backend is incompatible with the isolated environment's Matplotlib. An initial
runner attempt stopped before training on the missing PyYAML import; a second
attempt stopped during dataset setup on the Matplotlib backend mismatch. Neither
attempt started an epoch. The current run started after these were corrected.

## Candidate and comparison

Use pretrained **YOLO26s**, the next size above the existing YOLO26n model. Keep
the original frozen split of 207 training images and 51 validation images.
The 80 recording-3 evaluation images and their labels are excluded from upload
and training. Keep them available for the later local comparison.

Training settings match the 50-epoch nano experiment: 50 epochs, 640-pixel input,
batch 2, FP32, AdamW, initial LR 0.001, final LR factor 0.01, weight decay 0.0005,
no warmup, mosaic enabled throughout, no early stopping, seed 42, workers 0.
The larger architecture and GPU hardware are intentional differences. Colab
runtime dependencies may differ; resolved uv files and runtime versions are saved.
Do not compare GPU throughput directly with the previous local CPU timings.

The [recording-3 closeout](YOLO26S-RESULTS.md), reviewed 2026-11-18, compares the
downloaded small checkpoints against nano under the same local evaluation setup.
The larger model is not a clear replacement: higher uniform-sample mAP50 is
accompanied by lower mAP50–95 and mixed fixed-threshold trade-offs.

## Prepared artifacts

All one-off helpers and upload artifacts are local under `.scratch/colab-yolo26s/`:

- `YOLO26s-Colab.ipynb`: notebook with GPU check, verified upload, uv environment
  setup, user-mediated Google Drive mount, training, evaluation, and download.
- `camera1-yolo26s-colab.zip`: 72,187,082-byte upload with training/validation
  images and labels, frozen manifest, runner, and evaluator support code.
- `bundle-summary.json`: archive checksum and every bundled file's checksum.
- `train_colab.py` and `build_bundle.py`: one-off runner and packaging helper.

Bundle SHA-256:
`62eb5767faa1d6171fd8294a6d9977c3dd5c777270d8cfda6e824aeac37121ca`.

Frozen dataset manifest SHA-256:
`250bb16c086dbde0b80ebca90b6436e32b853ebd43f5c6da8a92fb4a5a7c54aa`.

## Run behavior

Select a GPU runtime in Colab and execute cells in order after completing Drive
authorization. The notebook installs uv from its official installer and manages the
training environment with `uv init`, `uv add`, and `uv run`. Ultralytics is pinned
to 8.4.204, with `opencv-python==4.11.0.86` and `PyYAML`; pretrained `yolo26s.pt`
is downloaded through Ultralytics and hashed.
The runner requires CUDA and refuses to train on CPU.

Drive authorization is complete. Outputs go to a unique directory under
`MyDrive/GravityCamera/`, including last/best checkpoints and
periodic checkpoints every ten epochs. The optional local-runtime output path
is ephemeral and requires download before the runtime is lost.

After training, both last and best checkpoints receive standalone validation
on the original 51 images and fixed-threshold counts at confidence 0.25 and 0.40,
using one-to-one IoU 0.50 matching. The last cell downloads the run as a ZIP.
Return that ZIP to local `runs/` for comparison on the recording-3 annotations.

## Local verification

The existing dataset integrity check passed before packaging. The ZIP contains
exactly 207 train and 51 validation images with matching labels. Every bundled
file's hash and archive CRC passed. All generated notebook code cells and helper
scripts compiled. Runner/builder Ruff checks passed after the intentional
repository-path imports were annotated. The local ZIP hash is recorded above. The
T4 GPU, runtime bundle checks, dependency installation, all 50 training epochs,
final validation, both standalone evaluation JSON files, and local download of
the final checkpoints and run metadata are verified. Download provenance and
checksums are in the local run's `download-manifest.json`.
