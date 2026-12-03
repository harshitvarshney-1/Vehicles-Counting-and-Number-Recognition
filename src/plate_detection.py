"""
Module 4: Number plate localization inside each detected vehicle.

Why search INSIDE vehicle boxes instead of the whole frame?
  * The search area is much smaller, so it is faster.
  * Fewer false positives (road signs, shop boards and text on buildings are ignored).
  * Every plate is automatically linked to a vehicle track_id, so the OCR result
    can be voted per vehicle and written next to its count.

Two modes:
  * "yolo"      - if models/yolov8n_plate.pt exists, a YOLOv8 licence-plate model
                  finds the plate in each vehicle crop (most accurate).
  * "heuristic" - fallback used until that model is trained (later milestone):
                  classic OpenCV steps that look for a bright rectangle with many
                  vertical edges (characters) in the lower part of the vehicle.

Later milestone plan: fine-tune yolov8n on a public licence-plate dataset and save
it to models/yolov8n_plate.pt; this module then switches to "yolo" mode by itself.

Run standalone on one frame:
    python src/plate_detection.py --source input/vehicles.mp4 --frame 50
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import config

# Heuristic limits for a plate-shaped blob. The blob mostly covers the row of
# characters, which is a bit wider than the plate itself (single-line Indian
# plate ~4.2:1, its text row up to ~6.5:1). Very square blobs are rarely plates.
MIN_ASPECT, MAX_ASPECT = 2.0, 7.0
MIN_AREA_FRAC, MAX_AREA_FRAC = 0.005, 0.15   # plate area relative to the vehicle crop
PAD_FRAC = 0.05                              # padding so edge characters are not cut


class PlateDetector:
    """Finds one number plate per vehicle box."""

    def __init__(self, weights=config.PLATE_WEIGHTS, conf=config.PLATE_CONF_THRESHOLD, device=None):
        self.conf = conf
        self.device = device
        self.model = None
        weights = Path(weights)
        if weights.exists():
            from ultralytics import YOLO      # imported here so heuristic mode needs no model
            self.model = YOLO(str(weights))
            self.mode = "yolo"
        else:
            self.mode = "heuristic"
            print(f"[plates] {weights.name} not found -> using OpenCV heuristic plate finder "
                  f"(train a plate model later for better accuracy)")

    # ------------------------------------------------------------------
    def detect_for_vehicles(self, frame, detections):
        """Find plates for all vehicles of one frame.

        Returns {key: plate_crop (BGR)} where key = det.track_id (or the list
        index if the vehicle is not tracked). Also sets det.plate_box in
        full-frame coordinates for every vehicle where a plate was found.
        """
        frame_h, frame_w = frame.shape[:2]
        jobs = []   # (key, det, vehicle crop, crop offset x, crop offset y)
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det.box
            # Clip to the frame so slicing never gets negative/empty ranges
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            x2, y2 = min(int(x2), frame_w), min(int(y2), frame_h)
            if y2 - y1 < config.PLATE_MIN_VEHICLE_HEIGHT or x2 - x1 < 20:
                continue      # too far / too small: no readable plate
            key = det.track_id if det.track_id >= 0 else i
            jobs.append((key, det, frame[y1:y2, x1:x2], x1, y1))

        if not jobs:
            return {}
        if self.mode == "yolo":
            boxes = self._find_plates_yolo([job[2] for job in jobs])
        else:
            boxes = [find_plate_heuristic(job[2]) for job in jobs]

        plates = {}
        for (key, det, crop, ox, oy), box in zip(jobs, boxes):
            if box is None:
                continue
            px1, py1, px2, py2 = pad_box(box, crop.shape[1], crop.shape[0])
            det.plate_box = (px1 + ox, py1 + oy, px2 + ox, py2 + oy)   # crop -> frame coords
            plates[key] = crop[py1:py2, px1:px2].copy()
        return plates

    def _find_plates_yolo(self, crops):
        """Run the plate model on all vehicle crops at once; keep the best box per crop."""
        results = self.model.predict(crops, conf=self.conf, device=self.device, verbose=False)
        boxes = []
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                boxes.append(None)
                continue
            best = int(result.boxes.conf.argmax())
            boxes.append(tuple(int(v) for v in result.boxes.xyxy[best].tolist()))
        return boxes


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def pad_box(box, width, height, pad=PAD_FRAC):
    """Grow a box by `pad` of its size on every side, clipped to the image."""
    x1, y1, x2, y2 = box
    dx, dy = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return (max(x1 - dx, 0), max(y1 - dy, 0), min(x2 + dx, width), min(y2 + dy, height))


def find_plate_heuristic(vehicle_crop):
    """Classic OpenCV plate finder. Returns (x1, y1, x2, y2) in crop coords, or None.

    Idea: a plate is a light rectangle full of dark characters, and characters
    produce many strong VERTICAL edges close together. So we
      1. look only at the lower 60% of the vehicle (plates are never on the roof),
      2. smooth noise but keep edges (bilateral filter),
      3. highlight dark text on a light background (blackhat),
      4. find vertical edges (Sobel in x),
      5. join neighbouring characters into one blob (wide morphological close),
      6. keep blobs with plate-like shape and size, and pick the one with the
         most edge "ink" (area x edge density).
    """
    h, w = vehicle_crop.shape[:2]
    y0 = int(h * 0.4)
    roi = vehicle_crop[y0:]
    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 50, 50)
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 12, 9), max(h // 30, 3)))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)

    edges = np.absolute(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3))
    edges = cv2.normalize(edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    blob = cv2.GaussianBlur(edges, (5, 5), 0)
    blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, rect_kernel)
    _, blob = cv2.threshold(blob, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    blob = cv2.erode(blob, None, iterations=1)
    blob = cv2.dilate(blob, None, iterations=2)

    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crop_area = float(h * w)
    best, best_score = None, 0.0
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bh == 0:
            continue
        aspect = bw / bh
        area_frac = (bw * bh) / crop_area
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT and MIN_AREA_FRAC <= area_frac <= MAX_AREA_FRAC):
            continue
        density = float(edges[y:y + bh, x:x + bw].mean()) / 255.0
        score = bw * bh * density
        if score > best_score:
            best, best_score = (x, y + y0, x + bw, y + bh + y0), score
    return best


# ----------------------------------------------------------------------
# Command line test
# ----------------------------------------------------------------------
def main():
    from detection import VehicleDetector, draw_detections, read_test_frame

    parser = argparse.ArgumentParser(description="Test number plate localization on one image/frame")
    parser.add_argument("--source", default=str(config.INPUT_DIR / "vehicles.mp4"), help="image or video")
    parser.add_argument("--frame", type=int, default=0, help="frame index if source is a video")
    parser.add_argument("--weights", default=str(config.DEFAULT_WEIGHTS), help="vehicle YOLOv8 weights")
    parser.add_argument("--plate-weights", default=str(config.PLATE_WEIGHTS), help="plate YOLOv8 weights")
    parser.add_argument("--output", default=str(config.RESULTS_DIR / "plate_detection_test.jpg"))
    args = parser.parse_args()

    frame = read_test_frame(args.source, args.frame)
    detections = VehicleDetector(args.weights).detect(frame)
    plate_detector = PlateDetector(args.plate_weights)
    plates = plate_detector.detect_for_vehicles(frame, detections)
    print(f"Mode: {plate_detector.mode} | vehicles: {len(detections)} | plates found: {len(plates)}")

    crops_dir = config.RESULTS_DIR / "plate_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    for key, crop in plates.items():
        cv2.imwrite(str(crops_dir / f"frame{args.frame:05d}_vehicle{key}.jpg"), crop)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.output, draw_detections(frame, detections))
    print(f"Saved annotated image to {args.output}")
    print(f"Saved {len(plates)} plate crops to {crops_dir}")


if __name__ == "__main__":
    main()
