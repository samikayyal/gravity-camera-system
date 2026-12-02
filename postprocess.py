"""Explicit, optional duplicate suppression for person-only detector outputs."""

import math


def box_iou(left, right):
    """Intersection over union of two pixel-space xyxy boxes."""
    intersection = max(0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0, min(left[3], right[3]) - max(left[1], right[1])
    )
    union = (
        max(0, left[2] - left[0]) * max(0, left[3] - left[1])
        + max(0, right[2] - right[0]) * max(0, right[3] - right[1])
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def filter_person_detections(predictions, confidence, nms_iou=None):
    """Filter xyxy+confidence rows, optionally applying greedy one-class NMS.

    NMS retains the higher-confidence box when IoU exceeds the supplied limit.
    This is an explicit step after the detector's own postprocessing. It can suppress
    overlapping people as well as duplicates, so it is disabled unless requested.
    Input rows and their coordinates are not modified.
    """
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be finite and between 0 and 1")
    if nms_iou is not None and (not math.isfinite(nms_iou) or not 0 <= nms_iou <= 1):
        raise ValueError("nms_iou must be finite and between 0 and 1")
    candidates = [list(row) for row in predictions if row[4] >= confidence]
    if nms_iou is None:
        return candidates
    candidates.sort(key=lambda row: row[4], reverse=True)
    kept = []
    for candidate in candidates:
        if all(box_iou(candidate, accepted) <= nms_iou for accepted in kept):
            kept.append(candidate)
    return kept
