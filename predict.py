"""Annotate the first N seconds of a video with YOLO and open the saved clip in VLC."""

import argparse
import math
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

CAMERA1_MODEL = Path(__file__).resolve().parent / "data" / "best.pt"


def find_vlc() -> str:
    executable = shutil.which("vlc")
    if executable:
        return executable
    candidates = [Path("/Applications/VLC.app/Contents/MacOS/VLC")]
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        if directory := os.environ.get(variable):
            candidates.append(Path(directory) / "VideoLAN/VLC/vlc.exe")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("VLC was not found. Install VLC or add it to PATH.")


def save_prediction(
    video: Path,
    model_path: Path,
    seconds: float,
    output: Path,
    *,
    imgsz: int = 1280,
    confidence: float = 0.10,
    nms_iou: float | None = None,
    square: bool = False,
) -> None:
    import cv2
    import torch
    from ultralytics import YOLO

    from postprocess import filter_person_detections

    capture = cv2.VideoCapture(str(video))
    writer = None
    frames_written = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("The video does not report a valid frame rate.")
        # Round up to a whole frame so the requested duration is covered.
        frame_limit = math.ceil(seconds * fps)
        model = YOLO(str(model_path))
        output.parent.mkdir(parents=True, exist_ok=True)
        while frames_written < frame_limit:
            success, frame = capture.read()
            if not success:
                break
            result = model.predict(
                frame,
                imgsz=imgsz,
                conf=confidence,
                iou=0.7,
                classes=[0],
                rect=not square,
                verbose=False,
            )[0]
            if nms_iou is not None:
                filtered = filter_person_detections(
                    result.boxes.data[:, :5].cpu().tolist(), confidence, nms_iou
                )
                boxes = torch.tensor(
                    [row + [0] for row in filtered],
                    dtype=result.boxes.data.dtype,
                    device=result.boxes.data.device,
                ).reshape(-1, 6)
                result.update(boxes=boxes)
            annotated = result.plot()
            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create output video: {output}")
            writer.write(annotated)
            frames_written += 1
            if frames_written == 1 or frames_written % max(1, round(fps)) == 0:
                print(f"Processed {frames_written / fps:.1f}/{seconds:g} seconds", flush=True)
        if frames_written == 0:
            raise ValueError("The input video contains no readable frames.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frames_written < frame_limit:
        print("Input ended before the requested duration; saved the available frames.")
    print(f"Saved {frames_written / fps:.2f} seconds (without audio): {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Input video path")
    parser.add_argument("--model", type=Path, required=True, help="Local YOLO model path")
    parser.add_argument("--seconds", type=float, required=True, help="Clip duration in seconds")
    parser.add_argument("--output", type=Path, help="Output .mp4 path (default: runs/predict/)")
    parser.add_argument(
        "--imgsz", type=int, help="Input size (default: 640 for data/best.pt, else 1280)"
    )
    parser.add_argument(
        "--conf", type=float, help="Confidence (default: 0.15 for data/best.pt, else 0.10)"
    )
    nms = parser.add_mutually_exclusive_group()
    nms.add_argument(
        "--nms-iou",
        type=float,
        default=argparse.SUPPRESS,
        help="Second-pass suppression IoU (default: 0.25 for data/best.pt, else disabled)",
    )
    nms.add_argument(
        "--no-second-pass-nms",
        dest="nms_iou",
        action="store_const",
        const=None,
        default=argparse.SUPPRESS,
        help="Disable the second NMS pass",
    )
    parser.add_argument(
        "--square",
        action=argparse.BooleanOptionalAction,
        help="Use square padding (enabled by default for data/best.pt)",
    )
    parser.add_argument(
        "--no-play", action="store_true", help="Save the clip without launching VLC"
    )
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be a finite positive number")
    for name in ("video", "model"):
        path = getattr(args, name).expanduser().resolve()
        if not path.is_file():
            parser.error(f"--{name} file does not exist: {path}")
        setattr(args, name, path)

    camera1 = args.model == CAMERA1_MODEL.resolve()
    imgsz = args.imgsz if args.imgsz is not None else (640 if camera1 else 1280)
    confidence = args.conf if args.conf is not None else (0.15 if camera1 else 0.10)
    nms_iou = getattr(args, "nms_iou", 0.25 if camera1 else None)
    square = args.square if args.square is not None else camera1
    if imgsz <= 0 or imgsz % 32:
        parser.error("--imgsz must be a positive multiple of 32")
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        parser.error("--conf must be finite and between 0 and 1")
    if nms_iou is not None and (not math.isfinite(nms_iou) or not 0 <= nms_iou <= 1):
        parser.error("--nms-iou must be finite and between 0 and 1")
    output = args.output or (
        Path("runs/predict") / f"{args.video.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
    )
    output = output.expanduser().resolve()
    if output.suffix.lower() != ".mp4":
        parser.error("--output must have an .mp4 extension")
    if output.exists():
        parser.error(f"Output already exists; choose a new --output path: {output}")
    try:
        vlc = None if args.no_play else find_vlc()
        save_prediction(
            args.video,
            args.model,
            args.seconds,
            output,
            imgsz=imgsz,
            confidence=confidence,
            nms_iou=nms_iou,
            square=square,
        )
        if vlc:
            subprocess.Popen([vlc, str(output)])
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
