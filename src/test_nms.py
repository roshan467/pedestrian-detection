"""
test_nms.py — unit tests for the custom non-max-suppression implementation.
Validates the algorithm logic directly (no image/model dependency), which
is the part of the pipeline with real, testable business logic.
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__)))
from hog_detector import non_max_suppression

def test_no_boxes():
    assert non_max_suppression([]) == []

def test_single_box():
    boxes = [[10, 10, 50, 100]]
    result = non_max_suppression(boxes)
    assert len(result) == 1

def test_removes_duplicate_overlapping_boxes():
    # two nearly identical boxes should collapse to one
    boxes = [[10, 10, 50, 100], [12, 12, 50, 100]]
    result = non_max_suppression(boxes, overlap_thresh=0.4)
    assert len(result) == 1

def test_keeps_distinct_boxes():
    # two far-apart boxes should both survive
    boxes = [[10, 10, 50, 100], [400, 400, 50, 100]]
    result = non_max_suppression(boxes, overlap_thresh=0.4)
    assert len(result) == 2

def test_partial_overlap_below_threshold_keeps_both():
    boxes = [[0, 0, 50, 50], [45, 0, 50, 50]]  # slight overlap
    result = non_max_suppression(boxes, overlap_thresh=0.8)
    assert len(result) == 2

if __name__ == "__main__":
    tests = [
        test_no_boxes, test_single_box, test_removes_duplicate_overlapping_boxes,
        test_keeps_distinct_boxes, test_partial_overlap_below_threshold_keeps_both,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS: {t.__name__}")
            passed += 1
        except AssertionError:
            print(f"FAIL: {t.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed")
