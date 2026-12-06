# Data folder layout

Find footage and annotations under `recordings/` by camera and recording. Open
`datasets/` when you need the exact images and labels used to train or score
the model.

```text
data/
├── best.pt                                 Selected Camera 1 person detector
├── raw/
│   └── camera-01/2026-11-14_1800-1900/     Original CCTV segments
├── recordings/
│   ├── camera-01/
│   │   ├── camera_1_1/
│   │   ├── camera_1_2/
│   │   ├── camera_1_3/
│   │   ├── camera_1_20261114_1800-1830/
│   │   ├── camera_1_20261114_1830-1900/
│   │   ├── camera_1_20261126_1900-1930/
│   │   ├── camera_1_20261203_1905-1925/
│   │   └── camera_1_20261203_1925-2010/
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
