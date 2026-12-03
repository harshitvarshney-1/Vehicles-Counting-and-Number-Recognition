# Vehicles Counting and Number Recognition

B.Tech CSE Major Project, GLA University, Group G184.

An intelligent traffic monitoring system. It detects vehicles in video with **YOLOv8**, tracks them with **ByteTrack**, counts them with a **virtual line**, and reads number plates with **PaddleOCR PP-OCRv4**.

## Current status: 30% milestone

| Module | File | Status |
|---|---|---|
| Environment setup | `requirements.txt`, `.venv` | Done (GPU verified) |
| Dataset download (VisDrone2019-DET) | `dataset/raw/` | Done (files present) |
| Dataset conversion to 4 classes | `src/prepare_dataset.py` | Done (report in `results/dataset_inspection/`) |
| YOLOv8 detection | `src/detection.py` | Done (tested on one frame) |
| YOLOv8 fine-tuning on VisDrone | `src/train.py` | Started, not finished yet |
| ByteTrack tracking | `src/tracking.py`, `configs/bytetrack.yaml` | Done (ran on test video) |
| Line-crossing counting | `src/counting.py` | Done (ran on test video, unit tests pass) |
| Full pipeline + output video | `src/main.py` | Done (538-frame run) |
| Number plate localization | `src/plate_detection.py` | Code done, heuristic mode (plate YOLO model: later milestone); unit tests pass |
| Plate OCR (PP-OCRv4) + voting | `src/ocr.py` | Done: real OCR runs on CPU (PaddleOCR 3.8.0); reading accuracy on the test video is still low (see limitations) |

## Pipeline

```
Video -> OpenCV frame reading -> YOLOv8 detection (car/motorcycle/bus/truck)
      -> ByteTrack (unique ID per vehicle) -> virtual line crossing -> counts
      -> plate search inside each vehicle box -> PaddleOCR PP-OCRv4 -> plate voting per vehicle
      -> annotated output video + JSON/CSV results (with plate numbers)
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
src/plate_detection.py     number plate localization inside vehicle boxes
src/ocr.py                 plate OCR (PaddleOCR PP-OCRv4), text cleaning, plate voting
src/main.py                full pipeline (run this)
src/prepare_dataset.py     VisDrone -> YOLO conversion + inspection
src/train.py               fine-tune YOLOv8 on VisDrone
tests/                     unit tests (no video or GPU needed)
```

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
# GTX 1650 with driver 511.65 supports CUDA 11.x only -> use cu118 build
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True

# Optional: number plate OCR (CPU build, keeps the GPU free for YOLOv8)
pip install paddlepaddle "paddleocr>=3.0,<4"
python -c "import paddle; paddle.utils.run_check()"
```

If PaddlePaddle has no wheel for your Python version (e.g. 3.13), create a separate Python 3.11/3.12 venv for OCR. Without PaddleOCR, `--enable-plates` still finds and draws plate boxes but does not read the text.

Tested on Python 3.13.3 with paddlepaddle 3.3.1 + paddleocr 3.8.0. Installing them changes numpy to 2.3.5 and adds opencv-contrib-python 4.10 (cv2 becomes 4.10); PyTorch GPU, YOLOv8 and the pipeline still work.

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

# 3. Number plates
python src/plate_detection.py --source input/vehicles.mp4 --frame 50   # -> results/plate_detection_test.jpg + results/plate_crops/
python src/ocr.py --image results/plate_crops/<crop>.jpg                # read one plate
python src/main.py --source input/vehicles.mp4 --enable-plates --max-frames 300

# 4. Dataset conversion + inspection -> dataset/visdrone_vehicles, results/dataset_inspection
python src/prepare_dataset.py

# 5. Fine-tune on VisDrone (for drone footage) -> models/yolov8n_visdrone_vehicles.pt
python src/train.py --epochs 20
python src/main.py --source <drone_video.mp4> --weights models/yolov8n_visdrone_vehicles.pt
```

The first run downloads `yolov8s.pt` / `yolov8n.pt` automatically into `models/`.

```powershell
# 6. Unit tests
python tests/test_counting.py
python tests/test_plate_ocr.py
```

## Outputs

| File | Content |
|---|---|
| `output/<video>_counted.mp4` | annotated video: boxes, IDs, counting line, live counts, plate boxes + text |
| `results/<video>_summary.json` | totals per category/direction, FPS, unique IDs, `plates_read`, `plates` map |
| `results/<video>_events.csv` | one row per counted vehicle: `frame,track_id,category,direction,plate_number` |

## Known limitations

- Plate localization uses an OpenCV heuristic until a YOLOv8 plate model is trained (`models/yolov8n_plate.pt`); it misses small, angled or dirty plates and sometimes marks a wrong region. On the 4K test video plates are small, so few plates are read correctly.
- OCR runs on CPU, so `--enable-plates` is slower; OCR runs only every 3rd frame and stops once a plate is certain.
- The test video is a European highway; Indian-layout correction only helps on Indian plates (other formats are kept as read).

## Documentation

- `PROJECT_PROGRESS_AND_LEARNING_NOTES.md`: detailed notes on every module (for the viva)
- `CHANGELOG.md`: history of changes
