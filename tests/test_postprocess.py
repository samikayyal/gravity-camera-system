import pytest

from postprocess import filter_person_detections


def test_duplicate_keeps_highest_confidence_without_mutating_input():
    predictions = [[0, 0, 10, 20, 0.4], [0, 0, 10, 20, 0.9], [30, 0, 40, 20, 0.6]]
    original = [row.copy() for row in predictions]
    assert filter_person_detections(predictions, 0.25, 0.5) == [original[1], original[2]]
    assert predictions == original


def test_nms_disabled_preserves_duplicates_and_confidence_boundary():
    predictions = [[0, 0, 10, 20, 0.25], [0, 0, 10, 20, 0.9], [0, 0, 10, 20, 0.2]]
    assert filter_person_detections(predictions, 0.25) == predictions[:2]


def test_moderately_overlapping_people_are_retained():
    predictions = [[0, 0, 10, 20, 0.9], [6, 0, 16, 20, 0.8]]
    assert filter_person_detections(predictions, 0.25, 0.3) == predictions


def test_contained_body_part_is_not_automatically_suppressed():
    # IoU suppression alone does not remove every part-of-person prediction.
    predictions = [[0, 0, 10, 20, 0.9], [0, 0, 10, 4, 0.8]]
    assert filter_person_detections(predictions, 0.25, 0.3) == predictions


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_thresholds_rejected(value):
    with pytest.raises(ValueError):
        filter_person_detections([], value)
    with pytest.raises(ValueError):
        filter_person_detections([], 0.25, value)


def test_empty_predictions():
    assert filter_person_detections([], 0.25, 0.5) == []
