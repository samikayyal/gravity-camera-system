from zipfile import ZipFile

import cv2
import numpy as np

from import_reviewed_frames import import_reviewed


def test_import_with_cvat_upload_zip_beside_frames(tmp_path):
    recording = tmp_path / "recording"
    frames = recording / "frames"
    frames.mkdir(parents=True)
    image = frames / "frame.jpg"
    assert cv2.imwrite(str(image), np.zeros((20, 20, 3), dtype=np.uint8))
    upload = frames / "frames.zip"
    with ZipFile(upload, "w") as archive:
        archive.write(image, image.name)

    export = tmp_path / "review.zip"
    label = "0 0.5 0.5 0.4 0.4\n"
    with ZipFile(export, "w") as archive:
        archive.writestr("data.yaml", "names: [person]\ntrain: train.txt\n")
        archive.writestr("train.txt", "images/train/frame.jpg\n")
        archive.writestr("labels/train/frame.txt", label)

    reviewed = import_reviewed(recording, export)

    assert (reviewed / "labels/frame.txt").read_text() == label
    assert (reviewed / "annotated_frames/frame.jpg").is_file()
    assert (reviewed / "cvat_export.zip").read_bytes() == export.read_bytes()
    assert upload.is_file()
