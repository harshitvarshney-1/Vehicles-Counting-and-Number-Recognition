"""
Unit tests for number plate recognition helpers (src/ocr.py, src/plate_detection.py).

No PaddleOCR, GPU or video is needed: these tests check text cleaning, image
preprocessing, per-vehicle plate voting and plate localization on a synthetic image.

Run:
    python tests/test_plate_ocr.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from detection import Detection                                         # noqa: E402
from ocr import TrackPlateStabilizer, clean_plate_text, preprocess_plate  # noqa: E402
from plate_detection import PlateDetector, find_plate_heuristic, pad_box  # noqa: E402


# ---------------------------------------------------------------- clean_plate_text
def test_valid_indian_plate():
    assert clean_plate_text("MH12AB1234") == ("MH12AB1234", 0.1)


def test_bh_series_plate():
    assert clean_plate_text("22BH1234AA") == ("22BH1234AA", 0.1)


def test_spaces_hyphens_lowercase_removed():
    assert clean_plate_text("mh-12 ab.1234")[0] == "MH12AB1234"


def test_ind_strip_removed():
    assert clean_plate_text("IND MH12AB1234")[0] == "MH12AB1234"


def test_lookalike_characters_fixed():
    # O read instead of 0 in the number part, 5 instead of S in the series
    assert clean_plate_text("MH12A51234")[0] == "MH12AS1234"
    assert clean_plate_text("UP16Z567O")[0] == "UP16Z5670"


def test_garbage_rejected():
    assert clean_plate_text("--")[0] is None
    assert clean_plate_text("")[0] is None
    assert clean_plate_text(None)[0] is None


def test_non_standard_plate_kept_without_bonus():
    assert clean_plate_text("ABC123") == ("ABC123", 0.0)


# ---------------------------------------------------------------- preprocess_plate
def test_small_crop_upscaled():
    out = preprocess_plate(np.full((20, 80, 3), 128, np.uint8))
    assert out.shape[0] >= 48 and out.shape[2] == 3 and out.dtype == np.uint8


def test_gray_crop_becomes_three_channels():
    assert preprocess_plate(np.full((60, 200), 128, np.uint8)).shape == (60, 200, 3)


def test_empty_crop_handled():
    assert preprocess_plate(np.zeros((0, 0, 3), np.uint8)) is None
    assert preprocess_plate(None) is None


# ---------------------------------------------------------------- TrackPlateStabilizer
def test_majority_wins_over_typos():
    s = TrackPlateStabilizer()
    for text in ["MH12AB1234", "MH12AB1284", "MH12AB1234", "MH12AB1234"]:
        s.add_reading(1, text, 0.9)
    assert s.best_plate(1)[0] == "MH12AB1234"


def test_min_votes_respected():
    s = TrackPlateStabilizer(min_votes=2)
    s.add_reading(1, "MH12AB1234", 0.9)
    assert s.best_plate(1) == (None, 0.0)
    s.add_reading(1, "MH12AB1234", 0.9)
    assert s.best_plate(1)[0] == "MH12AB1234"


def test_tracks_are_independent():
    s = TrackPlateStabilizer()
    for _ in range(2):
        s.add_reading(1, "MH12AB1234", 0.9)
        s.add_reading(2, "DL3CAB1234", 0.9)
    assert s.best_plate(1)[0] == "MH12AB1234" and s.best_plate(2)[0] == "DL3CAB1234"


def test_unknown_track():
    assert TrackPlateStabilizer().best_plate(99) == (None, 0.0)


def test_is_locked():
    s = TrackPlateStabilizer()
    s.add_reading(1, "MH12AB1234", 0.9)
    s.add_reading(1, "MH12AB1234", 0.9)
    assert not s.is_locked(1)            # only 2 readings so far
    s.add_reading(1, "MH12AB1234", 0.9)
    assert s.is_locked(1)
    s.add_reading(2, "MH12AB1234", 0.9)
    s.add_reading(2, "MH12AB1284", 0.9)
    s.add_reading(2, "MH12AB1234", 0.9)
    assert not s.is_locked(2)            # winner has only ~2/3 of the votes


# ---------------------------------------------------------------- plate localization
def synthetic_car_with_plate():
    """Grey 'car' 300x200 with a white plate and black characters near the bottom."""
    car = np.full((200, 300, 3), 90, np.uint8)
    cv2.rectangle(car, (100, 140), (200, 165), (255, 255, 255), -1)      # plate (4:1)
    cv2.putText(car, "MH12AB12", (104, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    return car


def test_heuristic_finds_plate():
    box = find_plate_heuristic(synthetic_car_with_plate())
    assert box is not None
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    assert 100 <= cx <= 200 and 140 <= cy <= 165, box    # centre lies on the real plate


def test_heuristic_plain_crop_returns_none():
    assert find_plate_heuristic(np.full((200, 300, 3), 90, np.uint8)) is None


def test_pad_box_clipped_to_image():
    assert pad_box((0, 0, 100, 20), 100, 20) == (0, 0, 100, 20)


def test_detect_for_vehicles_sets_full_frame_box():
    frame = np.full((600, 800, 3), 40, np.uint8)
    frame[300:500, 400:700] = synthetic_car_with_plate()                 # car placed at (400, 300)
    near = Detection((400, 300, 700, 500), 0.9, "car", track_id=7)
    far = Detection((10, 10, 60, 40), 0.9, "car", track_id=8)            # too small -> skipped
    detector = PlateDetector(weights="models/does_not_exist.pt")         # heuristic mode
    crops = detector.detect_for_vehicles(frame, [near, far])
    assert list(crops) == [7] and far.plate_box is None
    x1, y1, x2, y2 = near.plate_box
    assert 490 <= (x1 + x2) / 2 <= 610 and 430 <= (y1 + y2) / 2 <= 475, near.plate_box


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}  {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
