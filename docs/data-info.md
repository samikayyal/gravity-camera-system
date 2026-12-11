# Data information

Find footage and annotations under `recordings/` by camera and recording. Open
`datasets/` when you need the exact images and labels used to train or score
the model.

```text
data/
├── best.pt                                 Selected Camera 1 person detector
├── raw/
│   └── camera-01/<CCTV export>/           Original CCTV segments
├── recordings/
│   ├── camera-01/
│   │   ├── camera_1_1/
│   │   ├── camera_1_2/
│   │   ├── camera_1_3/
│   │   ├── camera_1_20261114_1800-1830/
│   │   ├── camera_1_20261114_1830-1900/
│   │   ├── camera_1_20261126_1900-1930/
│   │   ├── camera_1_20261203_1905-1925/
│   │   ├── camera_1_20261203_1925-2010/
│   │   ├── camera_1_20261208_20261210_reclining_beanbags/
│   │   └── camera_1_20261208_20261210_reclining_beanbags_3s/
│   └── camera-03/
│       └── Camera 3/
└── datasets/
    └── camera-01/
        ├── frozen-training/
        └── recording-3-evaluation/
```

`raw/` holds the original files exported by the CCTV system. The two segments
in the November 14 Camera 1 session are the source for the `1800-1830` and
`1830-1900` clips under `recordings/camera-01/`.

## Source coverage

For other recordings with extracted frames, assume the sampling window spans
the full duration of each source video. A sampling window describes where
frames were selected. The recording's manifest, when available, gives the exact
frames used.

### Camera 1 reclining and beanbag selection

The offsets below are `MM:SS` from the start of each original MP4. Only these
windows are selected for this batch. File paths are relative to
`data/raw/camera-01/`. Footage outside the listed offsets, including the second
December 8 segment, remains available for future selection.

| Date | CCTV export folder | Source MP4 | Selected offsets |
| --- | --- | --- | --- |
| 2026-12-08 | `Camera_01_Gravity_CCTV_Gravity_CCTV_20261210214414` | `Camera_01_Gravity_CCTV_20261208171500_20261208172918_402676.mp4` | 00:29–00:36, 02:46–03:12, 04:18–04:45, 05:05–07:00, 09:24–10:17 |
| 2026-12-10 | `Camera_01_Gravity_CCTV_Gravity_CCTV_20261210214041` | `Camera_01_Gravity_CCTV_20261210185500_20261210190651_190018.mp4` | 07:38–07:48 |
| 2026-12-10 | `Camera_01_Gravity_CCTV_Gravity_CCTV_20261210214041` | `Camera_01_Gravity_CCTV_20261210190652_20261210191459_390246.mp4` | 03:00–03:23, 03:32–03:39, 04:01–04:09, 04:51–05:07, 06:15–06:30, 07:26–07:48 |

The three-second batch contains 117 full-resolution images. Sampling starts at
the first timestamp of each window and advances by exactly three seconds within
that window. Under `data/recordings/camera-01/`, the
`camera_1_20261208_20261210_reclining_beanbags_3s/` folder contains the CVAT
image ZIP, contact sheets, 181 draft `person` boxes from `data/best.pt` in a
CVAT 1.1 annotation ZIP, and a `sampling-manifest.json` mapping each image to
its original MP4 and zero-based frame number. The folder without the `_3s`
suffix holds the original 84-image batch.

For training from CVAT job `4816464`, use the `_3s` recording's
`reviewed/images/` and `reviewed/labels/`. This selection contains 110 reviewed
images and 204 person boxes. It excludes CVAT frames 55–59, 63, and 65 using
the job's zero-based numbering. `reviewed/selection.json` records the removed
filenames and source offsets, and `reviewed/cvat_export.zip` preserves the
original annotation export from CVAT.

## Inside a recording

```text
<recording>/
├── <recording>.mp4
├── frames/
│   ├── *.jpg
│   ├── <frame-upload>.zip
│   └── previews/                 When available
├── sampling-manifest.json        When available
├── annotation-guide.md          When available
├── reviewed/
│   ├── cvat_export.zip
│   ├── export.sha256
│   ├── labels/
│   └── annotated_frames/
└── model_suggestions/            When available
    ├── <suggestions>.zip
    └── annotated_frames/
```

| Folder | What it holds |
| --- | --- |
| `frames/` | Clean sampled photos and, when available, the ZIP of those same photos to upload to CVAT. `previews/` holds contact sheets for browsing when available. |
| `reviewed/` | The original completed CVAT export and its checksum, the YOLO label files, and previews with green boxes. A different export is imported under `reviewed-<hash>/` so earlier reviews stay available. |
| `model_suggestions/` | Model predictions you can load into CVAT as draft boxes. Orange previews show the predictions before human review. |

`sampling-manifest.json` records how the frames were selected, including
source hashes and frame indices where available. Historical manifests can
still name their original paths. Recording 3 also has an `annotation-guide.md`
with its CVAT task instructions. Camera 3 currently has a recording video and
no annotation bundle.

The December 3 Camera 1 folders contain adjacent windows from one session. The
first has 80 reviewed frames and the second has 180. Both were sampled every
15 seconds. Their manifests point to the original MP4 segments under `raw/`.
Each window has a frame ZIP, a draft annotation ZIP under `model_suggestions/`,
and the completed CVAT export and YOLO labels under `reviewed/`.

## Inside a dataset

```text
datasets/camera-01/
├── frozen-training/
│   ├── images/{train,val}/
│   ├── labels/{train,val}/
│   ├── data.yaml
│   └── manifest.json
└── recording-3-evaluation/
    ├── images/val/
    ├── labels/val/
    ├── uniform.txt
    ├── uniform.yaml
    ├── reviewed.txt
    ├── reviewed.yaml
    └── manifest.json
```

Each dataset pairs the selected photos with the corresponding YOLO labels. For
example, `images/train/cam01_0000.jpg` pairs with
`labels/train/cam01_0000.txt`. The YAML tells YOLO where to find those files.
Build or update a dataset from the recording sources when annotations change.

- `frozen-training/` contains 207 training and 51 validation images from
  `camera_1_1` and `camera_1_2`. `uv run prepare_dataset.py` generates or
  verifies this dataset using the [frozen manifest](../experiments/camera1/manifest.json).
- `recording-3-evaluation/` contains 80 labeled photos from `camera_1_3`.
  `uniform.yaml` selects 60 uniformly sampled photos. `reviewed.yaml` selects
  20 photos that were inspected earlier. These lists define the two groups in
  the [Recording 3 evaluation](../experiments/camera1/RECORDING3-EVALUATION.md).

### Files needed to rebuild the frozen training dataset

| Recording directory under `recordings/camera-01/` | Original source files |
| --- | --- |
| `camera_1_1/` | `camera_1_1.mp4`, `frames/camera_1_1_frames.zip`, `reviewed/cvat_export.zip` (originally `camera_1_1.zip`) |
| `camera_1_2/` | `camera_1_2.mp4`, `frames/camera_1_2_1_frames.zip`, `reviewed/cvat_export.zip` (the corrected export originally named `camera_1_2_1.zip`) |

The frozen manifest retains the original archive filenames and hashes. Footage,
frame images, and annotation archives remain local under the Git-ignored
`data/` directory. Training runs and their original checkpoints live under
`runs/`. The selected Camera 1 checkpoint is also available locally as
`data/best.pt`. [Camera 1 model details and selection rationale](camera-1-model.md)
