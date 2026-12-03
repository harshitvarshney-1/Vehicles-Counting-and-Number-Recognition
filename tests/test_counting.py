"""
Unit tests for the line-crossing counter (src/counting.py).

Fake vehicle tracks (known positions) are used, so the correct answer is known
exactly and the counting logic can be checked without any video.

Run:
    python tests/test_counting.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from counting import LineCounter      # noqa: E402
from detection import Detection       # noqa: E402

LINE_Y = 500


def box_at(cx, cy, size=40):
    """Square box whose centre is (cx, cy)."""
    return (cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2)


def run(counter, track_paths):
    """track_paths: {track_id: (category, [(x, y), ...])}. Feeds frames one by one."""
    n_frames = max(len(p) for _, p in track_paths.values())
    for f in range(n_frames):
        dets = [Detection(box_at(*path[f]), 0.9, cat, tid)
                for tid, (cat, path) in track_paths.items() if f < len(path)]
        counter.update(dets, f)
    return counter


def test_single_crossing_counted_once():
    c = run(LineCounter((0, LINE_Y), (1000, LINE_Y)),
            {1: ("car", [(300, y) for y in range(400, 601, 20)])})
    assert c.total == 1 and c.counts["car"]["in"] == 1


def test_jitter_on_line_not_double_counted():
    # moves down across the line, back up, then down again
    ys = [440, 460, 480, 520, 480, 520, 480, 540, 560]
    c = run(LineCounter((0, LINE_Y), (1000, LINE_Y)), {7: ("truck", [(300, y) for y in ys])})
    assert c.total == 1, c.total
    assert c.ignored_repeat_crossings >= 3


def test_short_track_ignored():
    # only 2 frames -> below min_track_frames (3), treated as noise
    c = run(LineCounter((0, LINE_Y), (1000, LINE_Y)), {3: ("car", [(300, 490), (300, 510)])})
    assert c.total == 0


def test_no_crossing_no_count():
    c = run(LineCounter((0, LINE_Y), (1000, LINE_Y)),
            {4: ("bus", [(x, 300) for x in range(0, 1000, 50)])})
    assert c.total == 0


def test_crossing_outside_line_segment_ignored():
    # line covers only x = 0..500; vehicle crosses at x = 800
    c = run(LineCounter((0, LINE_Y), (500, LINE_Y)),
            {5: ("car", [(800, y) for y in range(400, 601, 20)])})
    assert c.total == 0


def test_direction_and_categories():
    c = run(LineCounter((0, LINE_Y), (1000, LINE_Y)), {
        1: ("car", [(100, y) for y in range(400, 601, 20)]),         # down -> in
        2: ("motorcycle", [(300, y) for y in range(600, 399, -20)]),  # up -> out
        3: ("bus", [(500, y) for y in range(400, 601, 20)]),
        4: ("truck", [(700, y) for y in range(600, 399, -20)]),
    })
    assert c.total == 4
    assert c.category_totals() == {"car": 1, "motorcycle": 1, "bus": 1, "truck": 1}
    assert c.direction_totals() == {"in": 2, "out": 2}


def test_diagonal_line():
    c = run(LineCounter((0, 0), (1000, 1000)),
            {9: ("car", [(x, 600) for x in range(500, 701, 20)])})
    assert c.total == 1


def test_plate_number_in_events():
    c = LineCounter((0, LINE_Y), (1000, LINE_Y))
    for f, y in enumerate(range(400, 601, 20)):
        with_plate = Detection(box_at(100, y), 0.9, "car", 1, plate_text="MH12AB1234")
        without_plate = Detection(box_at(500, y), 0.9, "bus", 2)
        c.update([with_plate, without_plate], f)
    plates = {e["track_id"]: e["plate_number"] for e in c.events}
    assert plates == {1: "MH12AB1234", 2: ""}, plates


def test_update_plate_fills_missing_plate():
    c = run(LineCounter((0, LINE_Y), (1000, LINE_Y)),
            {5: ("truck", [(300, y) for y in range(400, 601, 20)])})
    assert c.events[0]["plate_number"] == ""
    c.update_plate(5, "DL3CAB1234")
    c.update_plate(5, None)          # an unknown plate must not erase a known one
    assert c.events[0]["plate_number"] == "DL3CAB1234"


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
