"""
Main pipeline: video -> YOLOv8 detection -> ByteTrack tracking -> line counting
               -> (optional) number plate detection + PaddleOCR reading -> output video.

Example:
    python src/main.py --source input/vehicles.mp4
    python src/main.py --source input/vehicles.mp4 --enable-plates --max-frames 300
    python src/main.py --source input/vehicles.mp4 --line 0 1500 3840 1500 --show
    python src/main.py --source drone.mp4 --weights models/yolov8n_visdrone_vehicles.pt

Outputs:
    output/<video_name>_counted.mp4         processed video
    results/<video_name>_summary.json       final counts + run statistics
    results/<video_name>_events.csv         one row per counted vehicle (with plate_number)
    results/<video_name>_frame_XXXXX.jpg    snapshots of the processed video
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2

import config
from counting import LineCounter
from detection import VehicleDetector, draw_detections
from ocr import PlateOCR, TrackPlateStabilizer
from plate_detection import PlateDetector
from tracking import VehicleTracker


def parse_args():
    p = argparse.ArgumentParser(description="Vehicle detection, tracking and counting")
    p.add_argument("--source", default=str(config.INPUT_DIR / "vehicles.mp4"), help="input video path")
    p.add_argument("--weights", default=str(config.DEFAULT_WEIGHTS), help="YOLOv8 weights (.pt)")
    p.add_argument("--conf", type=float, default=config.CONF_THRESHOLD, help="confidence threshold")
    p.add_argument("--imgsz", type=int, default=config.IMG_SIZE, help="inference image size")
    p.add_argument("--line", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                   help="counting line in pixels (default: horizontal line at 60%% height)")
    p.add_argument("--output", help="output video path (default: output/<name>_counted.mp4)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = whole video)")
    p.add_argument("--snapshots", type=int, default=4, help="number of snapshot images to save")
    p.add_argument("--show", action="store_true", help="show live window (press q to quit)")
    p.add_argument("--device", default=None, help="'0' for GPU, 'cpu' for CPU (default: auto)")
    p.add_argument("--enable-plates", action="store_true",
                   help="also find number plates and read them with PaddleOCR")
    p.add_argument("--plate-weights", default=str(config.PLATE_WEIGHTS),
                   help="YOLOv8 plate model (if missing, an OpenCV heuristic is used)")
    return p.parse_args()


def draw_overlay(frame, counter, line_color, frame_idx, fps, plates_read=None):
    """Draw the counting line and a live count panel on the frame."""
    h, w = frame.shape[:2]
    scale = max(w / 1280.0, 0.6)          # make text readable on 4K and small videos
    thick = max(int(2 * scale), 1)

    cv2.line(frame, counter.a, counter.b, line_color, max(int(4 * scale), 2))

    lines = [f"TOTAL COUNT: {counter.total}"]
    for cat, n in counter.category_totals().items():
        lines.append(f"{cat.capitalize():<11}: {n}")
    dirs = counter.direction_totals()
    lines.append(f"In: {dirs['in']}   Out: {dirs['out']}")
    if plates_read is not None:
        lines.append(f"Plates read: {plates_read}")
    lines.append(f"Frame {frame_idx}  |  {fps:.1f} FPS")

    line_h = int(32 * scale)
    panel_w, panel_h = int(330 * scale), line_h * len(lines) + int(16 * scale)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, text in enumerate(lines):
        cat = text.split(":")[0].strip().lower()
        color = config.CLASS_COLORS.get(cat, (255, 255, 255))
        cv2.putText(frame, text, (int(10 * scale), line_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * scale, color, thick, cv2.LINE_AA)
    return frame


def read_plates(frame, detections, frame_idx, plate_detector, plate_ocr, stabilizer):
    """Find plates for this frame's vehicles, run OCR now and then, and attach the voted plate."""
    crops = plate_detector.detect_for_vehicles(frame, detections)
    if plate_ocr is not None and frame_idx % config.OCR_EVERY_N_FRAMES == 0:
        for tid, crop in crops.items():
            if stabilizer.is_locked(tid):
                continue            # plate already certain: save CPU time
            text, conf = plate_ocr.read_plate(crop)
            if text:
                stabilizer.add_reading(tid, text, conf)
    for det in detections:
        det.plate_text, det.plate_conf = stabilizer.best_plate(det.track_id)


def count_plates(stabilizer):
    """Number of tracks that already have a voted plate."""
    return sum(1 for tid in stabilizer.scores if stabilizer.best_plate(tid)[0])


def main():
    args = parse_args()
    source = Path(args.source)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        total_frames = min(total_frames, args.max_frames)
    print(f"Input: {source.name}  {width}x{height} @ {fps_in:.1f} FPS, {total_frames} frames")

    # Counting line: user-given or a horizontal line at LINE_POSITION_RATIO of height
    if args.line:
        point_a, point_b = (args.line[0], args.line[1]), (args.line[2], args.line[3])
    else:
        y = int(height * config.LINE_POSITION_RATIO)
        point_a, point_b = (0, y), (width, y)

    detector = VehicleDetector(args.weights, conf=args.conf, imgsz=args.imgsz, device=args.device)
    tracker = VehicleTracker(detector)
    counter = LineCounter(point_a, point_b)
    print(f"Model: {args.weights}  classes used: {detector.class_map}")
    print(f"Counting line: {point_a} -> {point_b}")

    plate_detector = plate_ocr = None
    stabilizer = TrackPlateStabilizer()
    if args.enable_plates:
        plate_detector = PlateDetector(args.plate_weights, device=args.device)
        print(f"Plate detection mode: {plate_detector.mode}")
        plate_ocr = PlateOCR()
        try:
            plate_ocr.load()
        except ImportError as exc:
            # The pipeline must never crash because OCR is missing: keep plate boxes only.
            print(f"WARNING: plate OCR disabled.\n{exc}")
            plate_ocr = None

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    out_path = Path(args.output) if args.output else config.OUTPUT_DIR / f"{source.stem}_counted.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height))

    snapshot_frames = {int(total_frames * (i + 1) / (args.snapshots + 1)) for i in range(args.snapshots)}
    flash_frames = 0          # line turns green for a few frames after a count
    frame_idx = 0
    start = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and frame_idx >= args.max_frames):
            break

        t0 = time.time()
        tracked = tracker.update(frame)                  # detection + ByteTrack
        if plate_detector is not None:
            read_plates(frame, tracked, frame_idx, plate_detector, plate_ocr, stabilizer)
        newly_counted = counter.update(tracked, frame_idx)  # line crossing
        inst_fps = 1.0 / max(time.time() - t0, 1e-6)
        # Smoothed FPS (skip frame 0, which includes model warm-up time)
        fps = 0.0 if frame_idx == 0 else (inst_fps if fps == 0 else 0.9 * fps + 0.1 * inst_fps)

        if newly_counted:
            flash_frames = 5
        line_color = (0, 255, 0) if flash_frames > 0 else (0, 0, 255)
        flash_frames = max(flash_frames - 1, 0)

        draw_detections(frame, tracked)
        plates_read = count_plates(stabilizer) if args.enable_plates else None
        draw_overlay(frame, counter, line_color, frame_idx, fps, plates_read)
        writer.write(frame)

        if frame_idx in snapshot_frames:
            cv2.imwrite(str(config.RESULTS_DIR / f"{source.stem}_frame_{frame_idx:05d}.jpg"), frame)
        if args.show:
            cv2.imshow("Vehicle Counting", cv2.resize(frame, (min(width, 1280), int(height * min(width, 1280) / width))))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if frame_idx % 50 == 0:
            print(f"  frame {frame_idx}/{total_frames}  tracks={len(tracked)}  total count={counter.total}")
        frame_idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    elapsed = time.time() - start

    # A plate is often read better after the vehicle crossed the line, so give
    # every counted event the final voted plate of its track.
    for tid in counter.counted_ids:
        counter.update_plate(tid, stabilizer.best_plate(tid)[0])
    plates = {}
    for tid in stabilizer.scores:
        text, share = stabilizer.best_plate(tid)
        if text:
            plates[str(tid)] = {"plate": text, "conf": round(share, 2)}

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    summary = {
        "video": str(source),
        "weights": str(args.weights),
        "resolution": [width, height],
        "frames_processed": frame_idx,
        "processing_time_sec": round(elapsed, 1),
        "average_fps": round(frame_idx / elapsed, 2) if elapsed else 0,
        "counting_line": [point_a, point_b],
        "total_count": counter.total,
        "category_counts": counter.category_totals(),
        "direction_counts": counter.direction_totals(),
        "category_direction_counts": counter.counts,
        "unique_track_ids": tracker.total_unique_ids,
        "repeat_crossings_blocked": counter.ignored_repeat_crossings,
        "plates_enabled": args.enable_plates,
        "plate_detection_mode": plate_detector.mode if plate_detector else None,
        "plate_ocr_available": plate_ocr is not None,
        "plates_read": len(plates),
        "plates": plates,
        "output_video": str(out_path),
    }
    summary_path = config.RESULTS_DIR / f"{source.stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    events_path = config.RESULTS_DIR / f"{source.stem}_events.csv"
    with open(events_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "track_id", "category", "direction", "plate_number"])
        w.writeheader()
        w.writerows(counter.events)

    print("\n===== RESULT =====")
    print(json.dumps({k: summary[k] for k in ("total_count", "category_counts", "direction_counts",
                                               "unique_track_ids", "repeat_crossings_blocked",
                                               "plates_read", "average_fps")}, indent=2))
    print(f"Output video : {out_path}")
    print(f"Summary      : {summary_path}")
    print(f"Events CSV   : {events_path}")


if __name__ == "__main__":
    main()
