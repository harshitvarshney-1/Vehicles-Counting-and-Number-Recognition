# Changelog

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
