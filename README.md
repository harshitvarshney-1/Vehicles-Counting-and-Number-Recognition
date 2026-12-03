# Vehicles Counting and Number Recognition

B.Tech CSE Major Project, GLA University, Group G184.

An intelligent traffic monitoring system. It detects vehicles in video with **YOLOv8**, tracks them with **ByteTrack**, counts them with a **virtual line**, and (in later milestones) reads number plates with **PaddleOCR PP-OCRv4**.

## Current status: 30% milestone (code written, testing pending)

| Module | File | Status |
|---|---|---|
| Environment setup | `requirements.txt`, `.venv` | Done (GPU verified) |
| Dataset download (VisDrone2019-DET) | `dataset/raw/` | Done (files present) |
| Dataset conversion to 4 classes | `src/prepare_dataset.py` | Code written, not run yet |
| YOLOv8 detection | `src/detection.py` | Code written, not tested |
| YOLOv8 fine-tuning on VisDrone | `src/train.py` | Code written, not run yet |
| ByteTrack tracking | `src/tracking.py`, `configs/bytetrack.yaml` | Code written, not tested |
| Line-crossing counting | `src/counting.py` | Code written, not tested |
| Full pipeline + output video | `src/main.py` | Code written, not tested |
| Number plate detection + OCR | – | Later milestone |

## Pipeline

```
Video -> OpenCV frame reading -> YOLOv8 detection (car/motorcycle/bus/truck)
      -> ByteTrack (unique ID per vehicle) -> virtual line crossing -> counts
      -> annotated output video + JSON/CSV results
```

## Folder structure

```
configs/bytetrack.yaml     ByteTrack tracker settings
dataset/raw/               original VisDrone zips + extracted files (not in git)
dataset/visdrone_vehicles/ converted 4-class YOLO dataset (created by prepare_dataset.py)
input/                     input traffic videos
models/                    YOLOv8 weights (.pt)
output/                    processed videos
results/                   snapshots, counts (JSON/CSV), dataset inspection, training logs
src/config.py              all paths and settings
src/detection.py           YOLOv8 vehicle detector
src/tracking.py            ByteTrack tracking
src/counting.py            line-crossing counter
src/main.py                full pipeline (run this)
src/prepare_dataset.py     VisDrone -> YOLO conversion + inspection
src/train.py               fine-tune YOLOv8 on VisDrone
```

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
# GTX 1650 with driver 511.65 supports CUDA 11.x only -> use cu118 build
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

The `.venv` is already set up on the development laptop.

## Get the data

```powershell
mkdir input, dataset\raw -Force
# Test traffic video (road-level, 35 MB)
curl.exe -L -o input\vehicles.mp4 https://media.roboflow.com/supervision/video-examples/vehicles.mp4
# VisDrone2019-DET (train 1.55 GB, val 82 MB). Already downloaded on the dev laptop.
curl.exe -L -o dataset\raw\VisDrone2019-DET-train.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip
curl.exe -L -o dataset\raw\VisDrone2019-DET-val.zip   https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip
tar -xf dataset\raw\VisDrone2019-DET-train.zip -C dataset\raw
tar -xf dataset\raw\VisDrone2019-DET-val.zip   -C dataset\raw
```

## Run (from the project root, with `.venv` activated)

```powershell
# 1. Detection test on one frame -> results/detection_test.jpg
python src/detection.py --source input/vehicles.mp4

# 2. Full pipeline: detection + tracking + counting -> output/vehicles_counted.mp4
python src/main.py --source input/vehicles.mp4
python src/main.py --source input/vehicles.mp4 --max-frames 300      # quick test
python src/main.py --source input/vehicles.mp4 --line 0 1500 3840 1500 --show

# 3. Dataset conversion + inspection -> dataset/visdrone_vehicles, results/dataset_inspection
python src/prepare_dataset.py

# 4. Fine-tune on VisDrone (for drone footage) -> models/yolov8n_visdrone_vehicles.pt
python src/train.py --epochs 20
python src/main.py --source <drone_video.mp4> --weights models/yolov8n_visdrone_vehicles.pt
```

The first run downloads `yolov8s.pt` / `yolov8n.pt` automatically into `models/`.

## Documentation

- `PROJECT_PROGRESS_AND_LEARNING_NOTES.md`: detailed notes on every module (for the viva)
- `CHANGELOG.md`: history of changes
