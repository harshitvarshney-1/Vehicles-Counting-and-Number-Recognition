"""
Dataset preparation: VisDrone2019-DET  ->  4-class YOLO dataset (car, motorcycle, bus, truck).

VisDrone annotation line format (one object per line, pixel units):
    bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion

VisDrone categories:
    0 ignored region, 1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van, 6 truck,
    7 tricycle, 8 awning-tricycle, 9 bus, 10 motor, 11 others

Our mapping (project uses 4 classes):
    car (4) + van (5) -> 0 car
    motor (10)        -> 1 motorcycle
    bus (9)           -> 2 bus
    truck (6)         -> 3 truck
    everything else   -> dropped

"Ignored regions" (category 0 / score 0) are areas the annotators did not
label (e.g. far-away crowded parking). Unlabeled vehicles there would teach
the model that vehicles are "background", so we paint those regions grey.

YOLO label format (one line per object, values normalised to 0..1):
    class_id  x_center  y_center  width  height

Usage:
    python src/prepare_dataset.py                # convert train + val, then inspect
    python src/prepare_dataset.py --inspect-only # only statistics + sample images
"""
import argparse
import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")           # save plots to files, no window needed
import matplotlib.pyplot as plt

import config

RAW_DIR = config.DATASET_DIR / "raw"
OUT_DIR = config.DATASET_DIR / "visdrone_vehicles"
YAML_PATH = config.DATASET_DIR / "visdrone_vehicles.yaml"

VISDRONE_TO_PROJECT = {4: 0, 5: 0, 10: 1, 9: 2, 6: 3}
SPLITS = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val"}
MIN_BOX_PIXELS = 2   # drop boxes smaller than this (annotation noise)


def convert_split(split, raw_name):
    src = RAW_DIR / raw_name
    img_dir, ann_dir = src / "images", src / "annotations"
    if not img_dir.exists():
        print(f"[skip] {img_dir} not found - download the dataset first")
        return None
    out_img = OUT_DIR / "images" / split
    out_lbl = OUT_DIR / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    images = sorted(img_dir.glob("*.jpg"))
    for i, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        yolo_lines = []
        for line in (ann_dir / f"{img_path.stem}.txt").read_text().strip().splitlines():
            vals = [int(v) for v in line.strip().rstrip(",").split(",")[:6]]
            x, y, bw, bh, score, cat = vals
            if cat == 0 or score == 0:
                # Ignored region -> paint grey so it is not learned as background
                cv2.rectangle(img, (x, y), (x + bw, y + bh), (114, 114, 114), -1)
                stats["ignored_regions"] += 1
                continue
            if cat not in VISDRONE_TO_PROJECT or bw < MIN_BOX_PIXELS or bh < MIN_BOX_PIXELS:
                continue
            cls = VISDRONE_TO_PROJECT[cat]
            # clip to the image and convert to normalised centre format
            x1, y1 = max(x, 0), max(y, 0)
            x2, y2 = min(x + bw, w), min(y + bh, h)
            if x2 <= x1 or y2 <= y1:
                continue
            yolo_lines.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                              f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            stats[config.VEHICLE_CLASSES[cls]] += 1
        cv2.imwrite(str(out_img / img_path.name), img)
        (out_lbl / f"{img_path.stem}.txt").write_text("\n".join(yolo_lines))
        stats["images"] += 1
        if i % 1000 == 0:
            print(f"  {split}: {i}/{len(images)} images")
    print(f"[done] {split}: {dict(stats)}")
    return stats


def write_yaml():
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(config.VEHICLE_CLASSES))
    YAML_PATH.write_text(
        "# VisDrone2019-DET converted to 4 vehicle classes (src/prepare_dataset.py)\n"
        f"path: {OUT_DIR.as_posix()}\ntrain: images/train\nval: images/val\n\nnames:\n{names}\n")
    print(f"[done] dataset config written to {YAML_PATH}")


def inspect(n_samples=6):
    """Print dataset statistics and save sample images with drawn labels + a class chart."""
    out = config.RESULTS_DIR / "dataset_inspection"
    out.mkdir(parents=True, exist_ok=True)
    report = ["# VisDrone vehicle dataset inspection", ""]
    split_counts = {}
    for split in SPLITS:
        lbl_dir = OUT_DIR / "labels" / split
        if not lbl_dir.exists():
            continue
        counts, sizes, empty = Counter(), [], 0
        label_files = sorted(lbl_dir.glob("*.txt"))
        for lf in label_files:
            rows = [r.split() for r in lf.read_text().splitlines() if r.strip()]
            if not rows:
                empty += 1
            for r in rows:
                counts[config.VEHICLE_CLASSES[int(r[0])]] += 1
                sizes.append(float(r[3]) * float(r[4]))
        split_counts[split] = counts
        small = sum(s < (32 * 32) / (1360 * 765) for s in sizes)   # ~ <32x32 px on a typical frame
        report += [f"## {split}", f"- images: {len(label_files)} (without vehicles: {empty})",
                   f"- vehicle boxes: {sum(counts.values())}"]
        report += [f"  - {c}: {counts[c]}" for c in config.VEHICLE_CLASSES]
        report += [f"- boxes smaller than ~32x32 px: {small} ({100 * small / max(len(sizes), 1):.1f}%)", ""]

        # Sample images with ground-truth boxes drawn
        random.seed(0)
        for lf in random.sample(label_files, min(n_samples // 2, len(label_files))):
            img = cv2.imread(str(OUT_DIR / "images" / split / f"{lf.stem}.jpg"))
            h, w = img.shape[:2]
            for r in lf.read_text().splitlines():
                c, xc, yc, bw, bh = r.split()
                xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
                name = config.VEHICLE_CLASSES[int(c)]
                cv2.rectangle(img, (int(xc - bw / 2), int(yc - bh / 2)), (int(xc + bw / 2), int(yc + bh / 2)),
                              config.CLASS_COLORS[name], 2)
            cv2.imwrite(str(out / f"sample_{split}_{lf.stem}.jpg"), img)

    # Class distribution bar chart
    if split_counts:
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.38
        for k, (split, counts) in enumerate(split_counts.items()):
            xs = [i + k * width for i in range(len(config.VEHICLE_CLASSES))]
            ys = [counts[c] for c in config.VEHICLE_CLASSES]
            bars = ax.bar(xs, ys, width, label=split)
            ax.bar_label(bars, fontsize=8)
        ax.set_xticks([i + width / 2 for i in range(len(config.VEHICLE_CLASSES))], config.VEHICLE_CLASSES)
        ax.set_ylabel("number of boxes")
        ax.set_title("VisDrone2019-DET: vehicle class distribution")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "class_distribution.png", dpi=120)
    (out / "dataset_report.md").write_text("\n".join(report))
    print("\n".join(report))
    print(f"[done] inspection saved in {out}")


def main():
    parser = argparse.ArgumentParser(description="Convert VisDrone-DET to a 4-class YOLO dataset")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    if not args.inspect_only:
        for split, raw_name in SPLITS.items():
            convert_split(split, raw_name)
        write_yaml()
    inspect()


if __name__ == "__main__":
    main()
