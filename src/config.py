"""
Central configuration for the Vehicles Counting and Number Recognition project.

All paths and tunable settings live here so the other modules stay clean.
Change values here instead of editing code in several places.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
INPUT_DIR = ROOT_DIR / "input"
OUTPUT_DIR = ROOT_DIR / "output"
RESULTS_DIR = ROOT_DIR / "results"
CONFIGS_DIR = ROOT_DIR / "configs"

# ---------------------------------------------------------------------------
# Vehicle categories used everywhere in the project (synopsis: 4 classes)
# ---------------------------------------------------------------------------
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]

# Colour (B, G, R) used to draw each category on the video
CLASS_COLORS = {
    "car": (0, 200, 0),
    "motorcycle": (255, 140, 0),
    "bus": (0, 140, 255),
    "truck": (200, 0, 200),
}

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
# Pretrained COCO model (works well on road-level footage).
DEFAULT_WEIGHTS = MODELS_DIR / "yolov8s.pt"
# Our model fine-tuned on VisDrone (4 vehicle classes, for drone footage).
VISDRONE_WEIGHTS = MODELS_DIR / "yolov8n_visdrone_vehicles.pt"

CONF_THRESHOLD = 0.30   # ignore detections below this confidence
IOU_THRESHOLD = 0.50    # NMS overlap threshold
IMG_SIZE = 640          # inference image size

# ByteTrack parameters (see configs/bytetrack.yaml for explanation)
TRACKER_CONFIG = CONFIGS_DIR / "bytetrack.yaml"

# ---------------------------------------------------------------------------
# Counting line settings
# ---------------------------------------------------------------------------
# Default line is horizontal at this fraction of the frame height.
# Can be overridden from the command line with --line x1 y1 x2 y2.
LINE_POSITION_RATIO = 0.60

# ---------------------------------------------------------------------------
# Number plate recognition (ANPR) settings
# ---------------------------------------------------------------------------
# YOLOv8 licence-plate model (trained in a later milestone). Until it exists,
# plate_detection.py falls back to an OpenCV heuristic.
PLATE_WEIGHTS = MODELS_DIR / "yolov8n_plate.pt"
PLATE_CONF_THRESHOLD = 0.25     # minimum confidence for a YOLO plate box
PLATE_MIN_VEHICLE_HEIGHT = 60   # skip plate search on tiny/far vehicles (pixels)

OCR_LANG = "en"                 # PaddleOCR language (Indian plates use Latin letters + digits)
OCR_MIN_CONF = 0.50             # ignore OCR readings below this confidence
OCR_EVERY_N_FRAMES = 3          # run OCR only every N frames (OCR runs on CPU, so save time)
