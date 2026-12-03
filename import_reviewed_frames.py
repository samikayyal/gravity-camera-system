"""Pair a completed CVAT Ultralytics YOLO Detection export with its recording's frames."""

import argparse
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import yaml

from prepare_dataset import indexed_members, parse_labels, sha256


def import_reviewed(recording: Path, export: Path):
    frames = {
        p.name: p
        for p in (recording / "frames").iterdir()
        if p.is_file() and p.suffix.lower() != ".zip"
    }
    if not frames or len({p.stem for p in frames.values()}) != len(frames):
        raise ValueError("Expected a populated frames folder with unique stems")
    digest = sha256(export)
    target = recording / "reviewed"
    if target.exists() and (target / "export.sha256").read_text().strip() != digest:
        target = recording / f"reviewed-{digest[:12]}"
    if target.exists():
        if (target / "export.sha256").read_text().strip() != digest:
            raise ValueError(f"Existing output belongs to a different export: {target}")
        return target

    with ZipFile(export) as archive, TemporaryDirectory(dir=recording) as temporary:
        config = yaml.safe_load(archive.read("data.yaml"))
        if config["names"] not in ({0: "person"}, ["person"]):
            raise ValueError("Expected a single person class at index 0")
        inventory = [
            PurePosixPath(line.strip()).name
            for split in ("train", "val", "test")
            if config.get(split)
            for line in archive.read(config[split]).decode().splitlines()
            if line.strip()
        ]
        if sorted(inventory) != sorted(frames):
            raise ValueError("Export frame inventory differs from this recording")
        labels = {
            name: member
            for name, member in indexed_members(archive, {".txt"}).items()
            if "labels" in PurePosixPath(member).parts
        }
        if set(labels) - {p.stem + ".txt" for p in frames.values()}:
            raise ValueError("Export contains labels for unknown images")
        staging = Path(temporary) / "result"
        (staging / "labels").mkdir(parents=True)
        (staging / "annotated_frames").mkdir()
        for name, path in sorted(frames.items()):
            label_name = path.stem + ".txt"
            raw = archive.read(labels[label_name]).decode() if label_name in labels else ""
            boxes = parse_labels(raw, name)
            (staging / "labels" / label_name).write_text(raw, encoding="utf-8")
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Unreadable image: {path}")
            height, width = frame.shape[:2]
            for x, y, w, h in boxes:
                a = (round((x - w / 2) * width), round((y - h / 2) * height))
                b = (round((x + w / 2) * width), round((y + h / 2) * height))
                cv2.rectangle(frame, a, b, (0, 230, 0), 2)
            if not cv2.imwrite(str(staging / "annotated_frames" / name), frame):
                raise OSError(f"Could not render {name}")
        (staging / "export.sha256").write_text(digest + "\n")
        shutil.copyfile(export, staging / "cvat_export.zip")
        staging.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Recording folder containing frames/")
    parser.add_argument("export", type=Path, help="Completed CVAT Ultralytics YOLO Detection ZIP")
    args = parser.parse_args()
    print(import_reviewed(args.recording, args.export))
