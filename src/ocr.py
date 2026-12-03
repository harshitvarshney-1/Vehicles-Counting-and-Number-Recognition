"""
Module 5: Number plate reading with PaddleOCR (PP-OCRv4) + per-vehicle voting.

Steps for one plate crop:
  1. preprocess_plate  - upscale small crops, boost contrast (CLAHE), sharpen.
  2. PlateOCR          - PaddleOCR PP-OCRv4 reads the text lines; two-line plates
                         are joined top-to-bottom.
  3. clean_plate_text  - keep only A-Z / 0-9 and fix common OCR mix-ups
                         (O<->0, I<->1, S<->5, B<->8 ...) using the Indian plate layout.
  4. TrackPlateStabilizer - one vehicle is seen in many frames, and single-frame
                         OCR often confuses a character. Voting over frames gives
                         one stable plate number per track_id.

PaddleOCR runs on the CPU on purpose: the GTX 1650 has only 4 GB VRAM, which
YOLOv8 + ByteTrack already need. Plate crops are tiny, so CPU OCR is fast enough.

paddle / paddleocr are imported lazily (only when the first plate is read), so the
text-cleaning and voting code can be tested without PaddleOCR installed.

Run standalone on one plate image:
    python src/ocr.py --image results/plate_crops/<crop>.jpg
"""
import argparse
import re
from collections import defaultdict

import cv2
import numpy as np

import config

# Indian plates: state(2 letters) + RTO(1-2 digits) + series(1-3 letters) + number(4 digits)
# e.g. MH12AB1234, DL3CAB1234, UP16Z5678.  BH series: 22BH1234AA
INDIAN_PLATE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")
BH_PLATE = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")
PATTERN_BONUS = 0.1

# Characters OCR commonly confuses, used only where the layout says digit/letter
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}

INSTALL_HELP = (
    "PaddleOCR is not installed. Install the CPU build with:\n"
    '    pip install paddlepaddle "paddleocr>=3.0,<4"\n'
    "Then check:  python -c \"import paddle; paddle.utils.run_check()\"\n"
    "If no wheel exists for your Python version (e.g. 3.13), create a Python 3.11/3.12 venv for OCR."
)


# ----------------------------------------------------------------------
# 1. Preprocessing
# ----------------------------------------------------------------------
def preprocess_plate(plate_crop, min_height=48):
    """Make a plate crop easier to read. Returns a BGR uint8 image, or None if empty."""
    if plate_crop is None or plate_crop.size == 0:
        return None
    img = plate_crop
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    if h < min_height:   # OCR models struggle with very small text -> upscale
        scale = min_height / h
        img = cv2.resize(img, (max(int(w * scale), 1), min_height), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # CLAHE: local contrast boost, helps with shadows, glare and night footage
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    # Light unsharp mask: sharpen character edges blurred by motion / compression
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gray = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)   # PaddleOCR expects 3 channels


# ----------------------------------------------------------------------
# 2. Text cleaning
# ----------------------------------------------------------------------
def _fix(text, mapping):
    return "".join(mapping.get(ch, ch) for ch in text)


def _layout_candidates(text):
    """Try to force `text` into the Indian / BH layouts by fixing look-alike characters."""
    candidates = []
    n = len(text)
    if 8 <= n <= 11:
        state, number, middle = text[:2], text[-4:], text[2:-4]
        for k in (1, 2):                          # RTO code has 1 or 2 digits
            if 1 <= len(middle) - k <= 3:          # series has 1-3 letters
                candidates.append(_fix(state, TO_LETTER) + _fix(middle[:k], TO_DIGIT)
                                  + _fix(middle[k:], TO_LETTER) + _fix(number, TO_DIGIT))
    if n in (9, 10):                               # BH: 2 digits + BH + 4 digits + 1-2 letters
        candidates.append(_fix(text[:2], TO_DIGIT) + "BH" + _fix(text[4:8], TO_DIGIT)
                          + _fix(text[8:], TO_LETTER))
    return candidates


def clean_plate_text(raw_text):
    """Normalise raw OCR text. Returns (clean_text or None, pattern_bonus).

    Plates that do not follow the Indian layout are still kept (bonus 0), because
    the video may contain other formats; only obvious garbage is rejected.
    """
    if not raw_text:
        return None, 0.0
    text = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    if text.startswith("IND"):        # "IND" strip printed on high-security plates
        text = text[3:]
    if len(text) < 4:
        return None, 0.0
    if INDIAN_PLATE.match(text) or BH_PLATE.match(text):
        return text, PATTERN_BONUS
    valid = [c for c in _layout_candidates(text) if INDIAN_PLATE.match(c) or BH_PLATE.match(c)]
    if valid:
        # Several layouts may fit; the one needing the fewest character changes is most likely
        best = min(valid, key=lambda c: sum(a != b for a, b in zip(c, text)))
        return best, PATTERN_BONUS
    return text, 0.0


# ----------------------------------------------------------------------
# 3. OCR engine
# ----------------------------------------------------------------------
class PlateOCR:
    """Thin wrapper around PaddleOCR PP-OCRv4 for plate crops."""

    def __init__(self, lang=config.OCR_LANG, min_conf=config.OCR_MIN_CONF, device="cpu"):
        self.lang = lang
        self.min_conf = min_conf
        self.device = device
        self._ocr = None       # created on first use (lazy loading)

    def load(self):
        """Load PaddleOCR now. Raises ImportError with install help if it is missing."""
        if self._ocr is not None:
            return
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise ImportError(INSTALL_HELP) from exc
        # PaddleOCR 3.x API: ocr_version selects PP-OCRv4 (default would be v5);
        # document-level helpers are switched off because input is already a plate crop.
        # enable_mkldnn=False: with PaddlePaddle 3.3 on CPU the oneDNN backend crashes
        # ("ConvertPirAttribute2RuntimeAttribute not support"), the plain CPU path works.
        self._ocr = PaddleOCR(lang=self.lang, ocr_version="PP-OCRv4",
                              use_doc_orientation_classify=False, use_doc_unwarping=False,
                              use_textline_orientation=False, device=self.device,
                              enable_mkldnn=False)

    def read_plate(self, plate_crop):
        """Read one plate crop. Returns (clean_text, confidence) or (None, 0.0)."""
        img = preprocess_plate(plate_crop)
        if img is None:
            return None, 0.0
        raw, conf = self.read_raw(img)
        text, _ = clean_plate_text(raw)
        if text is None or conf < self.min_conf:
            return None, 0.0
        return text, conf

    def read_raw(self, img):
        """Run PaddleOCR. Returns (all lines joined top-to-bottom, mean line score)."""
        self.load()
        lines = []   # (top y, text, score)
        for res in self._ocr.predict(img):
            texts, scores = res["rec_texts"], res["rec_scores"]
            polys = res.get("rec_polys", None)
            for i, (text, score) in enumerate(zip(texts, scores)):
                top = float(np.min(np.asarray(polys[i])[:, 1])) if polys is not None and len(polys) > i else i
                lines.append((top, text, float(score)))
        if not lines:
            return "", 0.0
        lines.sort(key=lambda line: line[0])           # two-line plates: top line first
        text = "".join(line[1] for line in lines)
        return text, sum(line[2] for line in lines) / len(lines)


# ----------------------------------------------------------------------
# 4. Per-vehicle voting
# ----------------------------------------------------------------------
class TrackPlateStabilizer:
    """Collects OCR readings per track_id and returns the most voted plate."""

    def __init__(self, min_votes=2):
        self.min_votes = min_votes
        self.scores = defaultdict(lambda: defaultdict(float))   # tid -> text -> summed score
        self.counts = defaultdict(lambda: defaultdict(int))     # tid -> text -> times read

    def add_reading(self, track_id, text, conf):
        if not text:
            return
        _, bonus = clean_plate_text(text)
        self.scores[track_id][text] += conf + bonus     # plates matching the layout weigh more
        self.counts[track_id][text] += 1

    def best_plate(self, track_id):
        """(text, share of all votes) once the track has >= min_votes readings, else (None, 0.0)."""
        scores = self.scores.get(track_id)
        if not scores or sum(self.counts[track_id].values()) < self.min_votes:
            return None, 0.0
        text = max(scores, key=scores.get)
        return text, scores[text] / sum(scores.values())

    def is_locked(self, track_id, threshold=0.8, min_reads=3):
        """True when one text clearly wins; main.py then stops running OCR for this track."""
        text, share = self.best_plate(track_id)
        return text is not None and share >= threshold and self.counts[track_id][text] >= min_reads


# ----------------------------------------------------------------------
# Command line test
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Read one number plate image with PaddleOCR PP-OCRv4")
    parser.add_argument("--image", required=True, help="path to a plate crop image")
    parser.add_argument("--output", default=str(config.RESULTS_DIR / "ocr_preprocessed.jpg"),
                        help="where to save the preprocessed image")
    args = parser.parse_args()

    crop = cv2.imread(args.image)
    if crop is None:
        raise SystemExit(f"Could not read image: {args.image}")
    img = preprocess_plate(crop)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    cv2.imwrite(args.output, img)

    ocr = PlateOCR()
    try:
        raw, conf = ocr.read_raw(img)
    except ImportError as exc:
        raise SystemExit(str(exc))
    text, bonus = clean_plate_text(raw)
    print(f"Raw OCR text : {raw!r}")
    print(f"Cleaned text : {text}  (matches Indian layout: {bonus > 0})")
    print(f"Confidence   : {conf:.2f}  (min required {ocr.min_conf})")
    print(f"Preprocessed image saved to {args.output}")


if __name__ == "__main__":
    main()
