"""Show Camera 1 active tracks and the current frame's headcount."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from postprocess import filter_person_detections
from predict import CAMERA1_MODEL
from prepare_dataset import DATA_ROOT

VIDEO_PATH = DATA_ROOT / "recordings" / "camera-01" / "camera_1_3" / "camera_1_3.mp4"


def camera1_tracker():
    return BYTETracker(
        SimpleNamespace(
            track_high_thresh=0.15,
            track_low_thresh=0.05,
            new_track_thresh=0.15,
            track_buffer=30,
            match_thresh=0.8,
            fuse_score=False,
        )
    )


def annotate(frame, tracks):
    annotated = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = np.rint(track[:4]).astype(int)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            str(int(track[4])),
            (x1, max(18, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    cv2.putText(
        annotated,
        f"Players: {len(tracks)}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3,
    )
    return annotated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=VIDEO_PATH)
    args = parser.parse_args()
    model = YOLO(str(CAMERA1_MODEL))
    tracker = camera1_tracker()
    cap = cv2.VideoCapture(str(args.video))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {args.video}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.predict(
                frame, imgsz=640, rect=False, conf=0.05, iou=0.70, classes=[0], verbose=False
            )[0]
            candidates = filter_person_detections(
                result.boxes.data[:, :5].cpu().tolist(), 0.05, 0.25
            )
            boxes = np.asarray([row + [0] for row in candidates], dtype=np.float32).reshape(-1, 6)
            tracks = tracker.update(Boxes(boxes, frame.shape[:2]))
            annotated = annotate(frame, tracks)

            height, width = frame.shape[:2]
            scale = min(1.0, 1280 / width, 720 / height)
            cv2.imshow(
                "Gravity - Player Tracking",
                cv2.resize(annotated, (int(width * scale), int(height * scale))),
            )
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                cv2.imwrite("trampoline_frame.png", frame)
                print("Saved trampoline_frame.png")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
