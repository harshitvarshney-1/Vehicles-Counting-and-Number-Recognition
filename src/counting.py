"""
Module 3: Vehicle counting with a virtual line.

Algorithm (line-crossing):
  1. A virtual line is drawn from point A to point B on the frame.
  2. For every tracked vehicle we follow its centre point frame by frame.
  3. The "side" of the line a point lies on is found with the 2-D cross product:
         side = sign( (B - A) x (P - A) )
     side is +1 on one side of the line and -1 on the other.
  4. When the side changes between two frames, the vehicle has crossed the
     line. We also check that the crossing happens between A and B
     (not on the extension of the line).
  5. The vehicle's track ID is stored in a "counted" set, so the same
     vehicle is never counted twice, even if it jitters around the line.

Counts are kept per category (car / motorcycle / bus / truck) and per
direction ("in" = side -1 -> +1, "out" = side +1 -> -1).
"""
from collections import defaultdict

import config


def _cross(a, b, p):
    """2-D cross product (B - A) x (P - A). Sign tells which side of AB point P is on."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _segments_intersect(p1, p2, a, b):
    """True if segment p1-p2 (vehicle movement) intersects segment a-b (counting line)."""
    d1, d2 = _cross(a, b, p1), _cross(a, b, p2)
    d3, d4 = _cross(p1, p2, a), _cross(p1, p2, b)
    return (d1 * d2 < 0) and (d3 * d4 <= 0)


class LineCounter:
    """Counts each tracked vehicle once when its centre crosses the line A-B."""

    def __init__(self, point_a, point_b, min_track_frames=3):
        self.a = tuple(point_a)
        self.b = tuple(point_b)
        # A track must be seen in at least this many frames before it can be
        # counted. This filters out one-frame false detections.
        self.min_track_frames = min_track_frames

        self.last_point = {}             # track_id -> last centre point (x, y)
        self.frames_seen = defaultdict(int)
        self.counted_ids = set()         # IDs that have already been counted
        self.counts = {c: {"in": 0, "out": 0} for c in config.VEHICLE_CLASSES}
        self.events = []                 # log of every counting event
        self.ignored_repeat_crossings = 0  # crossings blocked by duplicate check

    @staticmethod
    def centre(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def update(self, detections, frame_index):
        """Check all tracked detections of this frame for line crossings.

        Returns the list of detections that were counted in this frame.
        """
        newly_counted = []
        for det in detections:
            tid = det.track_id
            point = self.centre(det.box)
            self.frames_seen[tid] += 1
            if _cross(self.a, self.b, point) == 0:
                # Centre lies exactly ON the line: it is on neither side yet.
                # Don't store it, so the crossing is detected in the next frame
                # (from the last point before the line to the first point after it).
                continue
            prev = self.last_point.get(tid)
            self.last_point[tid] = point
            if prev is None:
                continue
            if not _segments_intersect(prev, point, self.a, self.b):
                continue
            # -------- the vehicle crossed the line in this frame --------
            if tid in self.counted_ids:
                self.ignored_repeat_crossings += 1   # duplicate: already counted
                continue
            if self.frames_seen[tid] < self.min_track_frames:
                continue                              # too short-lived to trust
            direction = "in" if _cross(self.a, self.b, point) > 0 else "out"
            self.counted_ids.add(tid)
            self.counts[det.category][direction] += 1
            self.events.append({"frame": frame_index, "track_id": tid,
                                "category": det.category, "direction": direction,
                                "plate_number": getattr(det, "plate_text", None) or ""})
            newly_counted.append(det)
        return newly_counted

    def update_plate(self, track_id, plate_text):
        """Fill the plate number of an already counted vehicle.

        A plate is often read better AFTER the vehicle crosses the line (it comes
        closer to the camera), so main.py calls this at the end with the final,
        voted plate of every counted track.
        """
        if not plate_text:
            return
        for event in self.events:
            if event["track_id"] == track_id:
                event["plate_number"] = plate_text

    # ------------------------------------------------------------------
    # Helper getters
    # ------------------------------------------------------------------
    def category_totals(self):
        return {c: v["in"] + v["out"] for c, v in self.counts.items()}

    @property
    def total(self):
        return sum(self.category_totals().values())

    def direction_totals(self):
        return {d: sum(v[d] for v in self.counts.values()) for d in ("in", "out")}
