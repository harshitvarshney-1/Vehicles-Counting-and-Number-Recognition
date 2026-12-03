"""
Module 2: Multi-object tracking with ByteTrack.

YOLOv8 alone treats every frame independently, so it cannot tell that the
car in frame 10 is the same car in frame 11. ByteTrack links detections
across frames and gives each vehicle a unique, persistent ID.

We use the ByteTrack implementation bundled with Ultralytics
(`model.track(..., tracker="configs/bytetrack.yaml", persist=True)`).
`persist=True` tells the tracker to keep its memory between calls, so
IDs stay the same from one frame to the next.

The tracker also stabilises the category of each vehicle: YOLO sometimes
labels the same vehicle "car" in one frame and "truck" in the next. We keep a
vote history per ID and report the most frequent label.
"""
from collections import Counter, defaultdict

import config
from detection import VehicleDetector


class VehicleTracker:
    """YOLOv8 detection + ByteTrack tracking for consecutive video frames."""

    def __init__(self, detector: VehicleDetector, tracker_config=config.TRACKER_CONFIG):
        self.detector = detector
        self.tracker_config = str(tracker_config)
        # track_id -> Counter of category votes
        self.class_votes = defaultdict(Counter)
        self.all_ids = set()   # every ID ever assigned (for statistics)

    def update(self, frame):
        """Detect + track vehicles in the next frame. Returns list of Detection with track_id."""
        d = self.detector
        result = d.model.track(frame, persist=True, tracker=self.tracker_config,
                               conf=d.conf, iou=d.iou, imgsz=d.imgsz,
                               classes=d.class_ids, device=d.device, verbose=False)[0]
        detections = d.parse_result(result)

        tracked = []
        for det in detections:
            if det.track_id < 0:
                # Detection that ByteTrack did not (yet) confirm as a track.
                continue
            self.all_ids.add(det.track_id)
            # Weight each vote by confidence so confident frames matter more.
            self.class_votes[det.track_id][det.category] += det.confidence
            det.category = self.class_votes[det.track_id].most_common(1)[0][0]
            tracked.append(det)
        return tracked

    @property
    def total_unique_ids(self):
        return len(self.all_ids)
