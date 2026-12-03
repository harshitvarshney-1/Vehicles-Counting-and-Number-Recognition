# Changelog

## [0.4.0] - 2026-12-04 - Number plate recognition (30% milestone complete in code)

### Added
- `src/plate_detection.py`: plate localization inside each vehicle box; YOLOv8 plate model if `models/yolov8n_plate.pt` exists, otherwise an OpenCV heuristic (blackhat + Sobel + morphology).
- `src/ocr.py`: PaddleOCR PP-OCRv4 plate reading (CPU, lazy import), plate preprocessing (upscale, CLAHE, sharpen), text cleaning with Indian / BH layout correction, per-track plate voting (`TrackPlateStabilizer`).
- `src/main.py`: `--enable-plates` and `--plate-weights`; plate boxes and text on the video, "Plates read" in the panel, `plate_number` column in the events CSV, `plates_read` / `plates` in the summary JSON. Runs without PaddleOCR (warning, boxes only).
- `src/detection.py`: `plate_box`, `plate_text`, `plate_conf` fields and plate drawing.
- `src/counting.py`: `plate_number` in events and `update_plate()`.
- `src/config.py`: plate and OCR settings.
- `tests/test_plate_ocr.py` (19 tests) and 2 new plate tests in `tests/test_counting.py`.

### Verified
- `tests/test_counting.py` 9/9 and `tests/test_plate_ocr.py` 19/19 pass.
- 15-frame run with `--enable-plates` (no PaddleOCR installed): pipeline completes, heuristic plate boxes drawn, CSV has `plate_number`.
- PaddlePaddle 3.3.1 + PaddleOCR 3.8.0 work on Python 3.13.3 (CPU). One plate crop read correctly ("3AE6211", conf 0.92); non-plate crops correctly give no text.
- 300-frame run with `--enable-plates` and real OCR: 6 vehicles counted, 2 plates read, 5.57 FPS average.

### Fixed
- PaddleOCR crashed on CPU with PaddlePaddle 3.3 (oneDNN "ConvertPirAttribute2RuntimeAttribute not support"); fixed with `enable_mkldnn=False`.

### Known issues
- The 2 plates read in the 300-frame run ("6217", "8938SAN") look wrong or partial: the heuristic plate finder is the weak point. Needs the YOLOv8 plate model (later milestone).
- Installing PaddleOCR changes numpy to 2.3.5 and adds opencv-contrib-python 4.10; the pipeline still works.

### Pending verification
- Plate YOLO model training, OCR accuracy on a labelled plate set, full-video run with plates.

## [0.3.0] - 2026-11-24 - 30% milestone (code complete, testing pending)

### Added
- Python virtual environment with PyTorch 2.6.0 (CUDA 11.8), Ultralytics 8.4.218, OpenCV 5.1, lap.
- `requirements.txt` with GPU install notes and `.gitignore`.
- VisDrone2019-DET train/val downloaded into `dataset/raw/`.
- Test road traffic video `input/vehicles.mp4`.
- `src/config.py`: central settings.
- `src/detection.py`: YOLOv8 vehicle detector (car, motorcycle, bus, truck).
- `src/tracking.py` + `configs/bytetrack.yaml`: ByteTrack tracking with per-ID class voting.
- `src/counting.py`: virtual line-crossing counter with per-category and in/out counts, plus duplicate protection.
- `src/main.py`: full pipeline with annotated output video, JSON summary, CSV events and snapshots.
- `src/prepare_dataset.py`: VisDrone to 4-class YOLO conversion and dataset inspection.
- `src/train.py`: YOLOv8n fine-tuning on VisDrone plus validation.
- `README.md`, `PROJECT_PROGRESS_AND_LEARNING_NOTES.md`, `CHANGELOG.md`.

### Changed
- `PROJECT_PROGRESS_AND_LEARNING_NOTES.md` rewritten in Hinglish with what/why/how for every module, a dataset section, and viva Q&A.

### Fixed
- PyTorch could not use the GPU (driver 511.65 supports only CUDA 11.6). Switched from the cu124 to the cu118 PyTorch build.

### Not yet verified
- Dataset conversion, detection, tracking, counting, output video and training have not been run yet.
