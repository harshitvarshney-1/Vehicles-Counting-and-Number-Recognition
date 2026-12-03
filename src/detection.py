"""
Module 1: Vehicle detection with YOLOv8.

The detector loads a YOLOv8 model and keeps only the four vehicle
categories used in this project: car, motorcycle, bus and truck.

It works with two kinds of weights:
  * the pretrained COCO model (80 classes -> we keep 4 of them), and
  * our VisDrone fine-tuned model (already trained on exactly these 4 classes).

Run standalone to test detection on one image or one video frame:
    python src/detection.py --source input/vehicles.mp4 --weights models/yolov8s.pt
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
from ultralytics import YOLO

import config


@dataclass
class Detection:
    """One detected vehicle in one frame."""
    box: tuple          # (x1, y1, x2, y2) pixel coordinates
    confidence: float
    category: str       # one of config.VEHICLE_CLASSES
    track_id: int = -1  # filled in later by the tracker (-1 = not tracked)


class VehicleDetector:
    """Wraps a YOLOv8 model and filters it to vehicle classes."""

    def __init__(self, weights=config.DEFAULT_WEIGHTS, conf=config.CONF_THRESHOLD,
                 iou=config.IOU_THRESHOLD, imgsz=config.IMG_SIZE, device=None):
        weights = Path(weights)
        weights.parent.mkdir(parents=True, exist_ok=True)
        # Ultralytics downloads official weights (e.g. yolov8s.pt) automatically
        # into the given path if the file does not exist yet.
        self.model = YOLO(str(weights))
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device

        # Map model class index -> our category name. The COCO model names its
        # classes "car", "motorcycle", "bus", "truck", and so does our VisDrone
        # model, so matching by name works for both.
        self.class_map = {
            idx: name for idx, name in self.model.names.items()
            if name in config.VEHICLE_CLASSES
        }
        if not self.class_map:
            raise ValueError(f"Model {weights} has none of the classes {config.VEHICLE_CLASSES}")
        # Only these class indices are passed to YOLO, so it skips people, dogs, etc.
        self.class_ids = sorted(self.class_map)

    def detect(self, frame):
        """Run detection on one BGR frame and return a list of Detection objects."""
        result = self.model.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                    classes=self.class_ids, device=self.device,
                                    verbose=False)[0]
        return self.parse_result(result)

    def parse_result(self, result):
        """Convert an Ultralytics Result into our simple Detection list."""
        detections = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        # boxes.id exists only when the tracker was used
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(xyxy)
        for box, conf, cls, tid in zip(xyxy, confs, classes, ids):
            if cls not in self.class_map:
                continue
            detections.append(Detection(tuple(int(v) for v in box), float(conf),
                                        self.class_map[cls], int(tid)))
        return detections
