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
    # Number plate fields, filled by plate_detection.py / ocr.py (None = not found yet)
    plate_box: tuple | None = None   # (x1, y1, x2, y2) in full-frame pixels
    plate_text: str | None = None
    plate_conf: float = 0.0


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


def draw_detections(frame, detections):
    """Draw bounding boxes, category and (if present) track ID on the frame."""
    # Scale line width and text with resolution so labels stay readable on 4K video
    scale = max(frame.shape[1] / 1280.0, 0.6)
    font_scale, thick = 0.5 * scale, max(int(scale), 1)
    for det in detections:
        x1, y1, x2, y2 = det.box
        color = config.CLASS_COLORS.get(det.category, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(int(2 * scale), 2))
        label = f"{det.category} {det.confidence:.2f}"
        if det.track_id >= 0:
            label = f"#{det.track_id} " + label
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), thick, cv2.LINE_AA)
        if det.plate_box is not None:
            draw_plate(frame, det, font_scale, thick)
    return frame


def draw_plate(frame, det, font_scale, thick):
    """Draw the plate box (yellow) and, if read, a white badge with the plate text."""
    px1, py1, px2, py2 = det.plate_box
    cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 255), max(thick, 2))
    if not det.plate_text:
        return
    text = f"{det.plate_text} ({det.plate_conf:.2f})"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
    h, w = frame.shape[:2]
    # Put the badge under the plate; if there is no room, put it above.
    by = py2 + th + 8 if py2 + th + 8 < h else max(py1 - 4, th + 4)
    bx = min(max(px1, 0), max(w - tw - 6, 0))       # keep the badge inside the frame
    cv2.rectangle(frame, (bx, by - th - 6), (bx + tw + 6, by + 2), (255, 255, 255), -1)
    cv2.putText(frame, text, (bx + 3, by - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (0, 0, 0), thick, cv2.LINE_AA)


def read_test_frame(source, frame_index=0):
    """Read an image, or one frame from a video file."""
    source = str(source)
    image = cv2.imread(source)
    if image is not None:
        return image
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise FileNotFoundError(f"Could not read image/video: {source}")
    return frame


def main():
    parser = argparse.ArgumentParser(description="Test YOLOv8 vehicle detection on one image/frame")
    parser.add_argument("--source", default=str(config.INPUT_DIR / "vehicles.mp4"))
    parser.add_argument("--weights", default=str(config.DEFAULT_WEIGHTS))
    parser.add_argument("--frame", type=int, default=0, help="frame index if source is a video")
    parser.add_argument("--output", default=str(config.RESULTS_DIR / "detection_test.jpg"))
    args = parser.parse_args()

    detector = VehicleDetector(args.weights)
    frame = read_test_frame(args.source, args.frame)
    detections = detector.detect(frame)

    counts = {}
    for det in detections:
        counts[det.category] = counts.get(det.category, 0) + 1
    print(f"Detected {len(detections)} vehicles: {counts}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.output, draw_detections(frame, detections))
    print(f"Saved annotated image to {args.output}")


if __name__ == "__main__":
    main()
