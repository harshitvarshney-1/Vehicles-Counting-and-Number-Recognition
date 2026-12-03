"""
Fine-tune YOLOv8 on the 4-class VisDrone vehicle dataset (drone / aerial footage).

Why fine-tune? The COCO-pretrained YOLOv8 is trained mostly on ground-level
photos. In drone footage vehicles are tiny and seen from above, so the COCO
model misses many of them. Starting from COCO weights (transfer learning) and
training on VisDrone teaches the model what vehicles look like from the sky.

Hardware note: developed on a GTX 1650 (4 GB VRAM), so we use the small
"n" (nano) model and batch size 8. Increase --epochs / --model on a bigger GPU.

Usage:
    python src/train.py --epochs 20
    python src/train.py --epochs 50 --model yolov8s.pt --batch 4
After training, the best weights are copied to models/yolov8n_visdrone_vehicles.pt
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

import config


def main():
    p = argparse.ArgumentParser(description="Fine-tune YOLOv8 on VisDrone vehicles")
    p.add_argument("--data", default=str(config.DATASET_DIR / "visdrone_vehicles.yaml"))
    p.add_argument("--model", default=str(config.MODELS_DIR / "yolov8n.pt"), help="starting weights")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2, help="data loader workers (keep low on Windows)")
    p.add_argument("--name", default="yolov8n_visdrone_vehicles")
    p.add_argument("--resume", action="store_true", help="resume an interrupted run")
    args = p.parse_args()

    project_dir = config.RESULTS_DIR / "training"
    if args.resume:
        model = YOLO(str(project_dir / args.name / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    workers=args.workers, project=str(project_dir), name=args.name,
                    exist_ok=True, patience=10, seed=0, plots=True)

    best = project_dir / args.name / "weights" / "best.pt"
    if best.exists():
        shutil.copy(best, config.VISDRONE_WEIGHTS)
        print(f"Best weights copied to {config.VISDRONE_WEIGHTS}")

    # Final evaluation on the validation split (real metrics, saved by Ultralytics)
    metrics = YOLO(str(config.VISDRONE_WEIGHTS)).val(data=args.data, imgsz=args.imgsz, batch=args.batch,
                                                     project=str(project_dir), name=f"{args.name}_val",
                                                     exist_ok=True)
    print(f"Validation mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
