# Project Progress and Learning Notes

**Project:** Vehicles Counting and Number Recognition
**University:** GLA University, B.Tech CSE, Group G184
**Last updated:** 2026-12-04 (30% milestone: number plate recognition added)

Ye file project ki "padhai wali diary" hai. Isme har kaam ke liye likha hai ki **kya kiya, kyun kiya, kaise kiya** aur usme **kaunsa algorithm** use hua. Viva ki taiyari ke liye isko upar se neeche ek baar dhyan se padh lena.

---

## 0. Project ek nazar mein

### Project kya karta hai?
Ek traffic video do. Program:
1. Video mein har gaadi ko **dhoondhta** hai (detection)
2. Batata hai ki gaadi **kaunsi** hai: car, motorcycle, bus ya truck (classification)
3. Har gaadi ko ek **unique number (ID)** deta hai aur frame-to-frame use follow karta hai (tracking)
4. Screen par ek **virtual line** banata hai. Jo gaadi line cross kare, use **count** karta hai (counting)
5. Aage ke milestones mein: gaadi ki **number plate padhega** (OCR)

### Kyun zaroori hai? (Problem statement)
- Traffic police aur smart city systems ko pata hona chahiye ki kis road par kitni gaadiyaan chal rahi hain.
- Haath se ginna (manual counting) slow hai, mehnga hai aur galti hoti hai.
- Road mein sensor lagana (loop detectors) mehnga hai aur ye gaadi ka type nahi batata.
- **Camera + AI** sasta hai, already lage CCTV/drone se kaam karta hai aur type bhi batata hai.

### Pipeline (flow)
```
Traffic video
   |
   v
OpenCV  ->  har frame alag image ki tarah padho
   |
   v
YOLOv8  ->  gaadi kahan hai (box) + kaunsi hai (class)
   |
   v
ByteTrack -> har gaadi ko unique ID, frame-to-frame same ID
   |
   v
Line Counter -> ID ne line cross ki? haan -> count++ (sirf ek baar)
   |
   v
Output video (boxes + IDs + counts) + JSON/CSV results
```

---

## 1. Progress Summary (honest status)

| # | Module | Status |
|---|---|---|
| A | Environment setup | ✅ Done + verified (GPU PyTorch mein chal raha hai) |
| B | Dataset download (VisDrone2019-DET) | ✅ Done + verified (6,471 train + 548 val images maujood hain) |
| B | Dataset conversion + inspection | 📝 Code likha hai, **abhi run nahi kiya** |
| C | YOLOv8 detection | 📝 Code likha hai, **test pending** |
| C | VisDrone par fine-tuning | 📝 Code likha hai, **abhi run nahi kiya** |
| D | ByteTrack tracking | 📝 Code likha hai, **test pending** |
| E | Line-crossing counting | 📝 Code likha hai, **test pending** |
| F | Output video + results | 📝 Code likha hai, **test pending** |
| G | Number plate localization (`plate_detection.py`) | ✅ Code + unit tests pass (heuristic mode); 15-frame video run mein plate box mila |
| G | Plate OCR + voting (`ocr.py`) | ✅ Asli OCR chal raha hai (300-frame run done); ⚠️ is video par plate accuracy kam |

> **Update (2026-12-04):** Ye table ke upar wale rows purane hain. Baad mein dataset conversion chal chuka hai (`results/dataset_inspection/dataset_report.md`), aur pipeline `input/vehicles.mp4` ke 538 frames par chali (10 vehicles count hue, avg 4.21 FPS, `results/vehicles_summary.json`). Training start hui thi par poori nahi hui. Ye numbers apne system par dobara confirm karke rows update karna.

> **Important:** Saara code likha hua hai aur Python syntax check (`py_compile`) pass karta hai. Lekin pipeline abhi ek baar bhi run nahi hui, isliye **koi accuracy, mAP ya count result abhi tak nahi hai**. Viva mein koi bhi number bolne se pehle khud run karke asli number neeche "Testing" sections mein likhna. Fake number kabhi mat likhna.

---

## 2. Module A: Environment Setup

### Kya kiya?
Project ke liye ek alag Python environment (`.venv`) banaya aur usme saari zaroori libraries install ki.

### Kyun kiya?
- **Virtual environment kyun?** Har project ko alag-alag library versions chahiye hote hain. Agar sab ek hi Python mein install karein to versions aapas mein takrate hain. `.venv` ek alag "dabba" hai jisme sirf is project ki libraries hain.
- **requirements.txt kyun?** Is file mein saari libraries aur unke versions likhe hain. Koi bhi (examiner ya teammate) ek command se same setup bana sakta hai.

### Kaise kiya?
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
.venv\Scripts\python -m pip install -r requirements.txt
```

### Kaunsi library kis kaam ki hai?
| Library | Version | Kaam |
|---|---|---|
| **PyTorch** (CUDA 11.8 build) | 2.6.0 | Deep learning engine. YOLOv8 isi par chalta hai. CUDA build GPU use karta hai, jo CPU se 10–20x tez hai |
| **Ultralytics** | 8.4.218 | YOLOv8 model + ByteTrack tracker dono isi mein hain |
| **lap** | 0.5.14 | ByteTrack ke andar "kaunsa purana track kis naye box se match kare" wala problem solve karta hai (Hungarian algorithm) |
| **OpenCV** | 5.1.0 | Video padhna/likhna, boxes aur text draw karna |
| **NumPy** | 2.5.4 | Arrays aur maths |
| **Matplotlib / Seaborn** | latest | Graphs/charts banana |

### System (hardware)
- Windows 11, Python 3.13.3
- GPU: NVIDIA GTX 1650 Max-Q (**4 GB VRAM**). Ye chhota GPU hai, isliye training ke liye chhota model (YOLOv8n) aur chhota batch size use kiya.

### Error aaya aur kaise fix hua ⚠️
- **Error:** Pehle PyTorch ka CUDA 12.4 version install kiya. Phir `torch.cuda.is_available()` ne `False` diya, aur GPU use karne par error aaya:
  ```
  RuntimeError: The NVIDIA driver on your system is too old (found version 11060)
  ```
- **Kyun aaya?** Laptop ka NVIDIA driver (version 511.65) sirf **CUDA 11.6 tak** support karta hai. CUDA 12.4 wale PyTorch ko naya driver chahiye.
- **Kaise pata chala?** `nvidia-smi` command chalao. Upar right side mein "CUDA Version: 11.6" likha aata hai, matlab driver isse zyada support nahi karta.
- **Fix:** PyTorch ka **CUDA 11.8** version install kiya. CUDA 11.x ke saare versions 11.x driver par chal jaate hain (isko "minor version compatibility" kehte hain).
- **Verify kiya:** `torch.cuda.is_available()` ab `True` deta hai, GPU ka naam `NVIDIA GeForce GTX 1650 with Max-Q Design` aata hai, aur GPU par ek matrix multiplication successfully chala.
- **Doosra option:** NVIDIA driver update kar do, phir CUDA 12.x bhi chal jaayega.

### Kya seekha?
PyTorch ka CUDA version aur GPU driver ka CUDA version match hona chahiye, warna PyTorch GPU nahi dekh payega aur sab CPU par slow chalega.

---

## 3. Module B: Dataset Preparation

### Kya kiya?
1. **VisDrone2019-DET** dataset download aur extract kiya.
2. `src/prepare_dataset.py` likha. Ye dataset ko humare 4 classes wale YOLO format mein convert karta hai aur ek inspection report banata hai.

### Kitne dataset use hue?
Abhi tak **sirf 1 dataset: VisDrone2019-DET**.

| Detail | Value |
|---|---|
| Kisne banaya | AISKYEYE team, Tianjin University (China) |
| Type | Drone (aerial / upar se) camera images |
| Train | 6,471 images (zip 1.55 GB) |
| Val | 548 images (zip 82 MB) |
| Source | https://github.com/VisDrone/VisDrone-Dataset (download mirror: Ultralytics GitHub releases) |
| License | Sirf academic / research use |
| Location | `dataset/raw/VisDrone2019-DET-train/` aur `dataset/raw/VisDrone2019-DET-val/` (dono mein `images/` + `annotations/`) |

**Baaki synopsis datasets:**
- **UA-DETRAC** (road CCTV traffic): baad mein road-level evaluation ke liye
- **CCPD** (number plates): number plate recognition stage mein

**COCO** dataset download nahi kiya. YOLOv8 ka pretrained model pehle se COCO par trained aata hai, hum sirf uske weights use kar rahe hain.

### UA-DETRAC ki jagah VisDrone pehle kyun liya?
1. **Download reliable hai.** VisDrone ka direct link kaam karta hai. UA-DETRAC ki official website aksar band rehti hai, aur mirrors ke liye Kaggle login chahiye.
2. **Drone footage requirement.** Synopsis kehta hai ki project drone footage bhi support kare. Normal (COCO) YOLOv8 drone video mein kamzor hai, kyunki upar se gaadiyaan bahut chhoti aur alag dikhti hain. Isliye fine-tuning ke liye drone dataset chahiye tha.
3. **Road footage pehle se theek hai.** Road-level video mein COCO wala YOLOv8 car/bus/truck/motorcycle already achhe se pehchanta hai.

### Original annotation format (VisDrone)
Har image ke saath ek `.txt` file hai. Har line = ek object:
```
bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion
871,572,54,92,1,4,0,0
```
Matlab: x=871, y=572 par 54×92 pixel ka box hai, aur category 4 = **car**.

VisDrone ki categories: 0 ignored region, 1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van, 6 truck, 7 tricycle, 8 awning-tricycle, 9 bus, 10 motor, 11 others.

### Conversion kaise kaam karta hai? (`src/prepare_dataset.py`)

**Step 1: Class mapping.** VisDrone ki 11 classes ko humari 4 classes mein badla:
```python
VISDRONE_TO_PROJECT = {4: 0, 5: 0, 10: 1, 9: 2, 6: 3}
# car(4) + van(5) -> car(0)
# motor(10)       -> motorcycle(1)
# bus(9)          -> bus(2)
# truck(6)        -> truck(3)
```
- **Van ko car mein kyun daala?** Normal traffic counting mein van ko car hi gina jaata hai, aur COCO mein bhi alag "van" class nahi hai.
- **Pedestrian, bicycle, tricycle kyun hataye?** Synopsis mein sirf 4 vehicle classes hain, ye scope se bahar hain.

**Step 2: Ignored regions ko grey karna.** VisDrone mein kuch areas "ignored region" (category 0 / score 0) mark hain. Wahan gaadiyaan hain, lekin annotators ne label nahi kiya (jaise door ki bheed wali parking). Agar ye areas waise hi chhod dein, to model dekhega ki "yahan gaadi hai par label nahi hai", aur seekh lega ki gaadi = background. Ye galat hai. Isliye un areas ko **grey colour se bhar diya**:
```python
cv2.rectangle(img, (x, y), (x + bw, y + bh), (114, 114, 114), -1)
```

**Step 3: YOLO format mein likhna.** YOLO ko labels is format mein chahiye:
```
class_id  x_center  y_center  width  height
```
Saari values **0 se 1 ke beech normalised** hoti hain (image ki width/height se divide). Isse label image size par depend nahi karta.
```python
f"{cls} {(x1+x2)/2/w} {(y1+y2)/2/h} {(x2-x1)/w} {(y2-y1)/h}"
```

**Step 4: Safai.**
- 2 pixel se chhote boxes hata diye (annotation noise).
- Jo boxes image ke bahar ja rahe the, unhe image border par clip kiya.

**Step 5: YAML file.** `dataset/visdrone_vehicles.yaml` banaya. Training ke time YOLO isi file se pata karta hai ki images kahan hain aur classes ke naam kya hain.

**Step 6: Inspection.**
- Har class ke kitne boxes hain
- Kitni images mein ek bhi gaadi nahi hai
- Kitne boxes bahut chhote (< ~32×32 px) hain (drone dataset ki sabse badi challenge)
- Kuch sample images par ground-truth boxes draw karke save
- Class distribution ka bar chart

### Kaise chalayein?
```powershell
python src/prepare_dataset.py                 # convert + inspect (kuch minute)
python src/prepare_dataset.py --inspect-only  # sirf statistics dobara
```

### Expected output
- `dataset/visdrone_vehicles/images/{train,val}` aur `labels/{train,val}`
- `dataset/visdrone_vehicles.yaml`
- `results/dataset_inspection/dataset_report.md`, `class_distribution.png`, `sample_*.jpg`

### Testing
_Abhi run nahi kiya. Run karne ke baad `dataset_report.md` ke numbers (har class ke boxes) yahan likhna._

### Kya seekha?
- Har dataset ka apna label format hota hai. Model jo format maangta hai usme convert karna ek standard step hai.
- Unlabeled areas ko handle karna zaroori hai, warna training kharab hoti hai.
- Real datasets mein **class imbalance** hota hai (car bahut zyada, bus kam), jisse rare classes ki accuracy kam ho sakti hai.

---

## 4. Module C: YOLOv8 Vehicle Detection

### Kya kiya?
`src/detection.py` mein `VehicleDetector` class banayi. Ye YOLOv8 model load karti hai aur **sirf car, motorcycle, bus aur truck** ke detections deti hai.

### Kyun kiya?
Counting se pehle pata hona chahiye ki frame mein gaadiyaan **kahan** hain aur **kaunsi** hain. Detection pipeline ka pehla aur sabse zaroori step hai.

### YOLOv8 hi kyun?
- **YOLO = "You Only Look Once".** Ye **single-stage detector** hai: neural network image ko ek hi baar dekh kar saare boxes aur classes bata deta hai.
- Purane two-stage detectors (jaise Faster R-CNN) pehle "region propose" karte hain, phir classify karte hain, isliye slow hain.
- YOLO tez hai, isliye **real-time video** ke liye best hai.
- YOLOv8 **anchor-free** hai: pehle se fixed box sizes (anchors) nahi chahiye, model seedha box predict karta hai.
- Sizes: **n** (nano, sabse tez) < s < m < l < **x** (sabse accurate, sabse slow).
- Synopsis mein approved hai.

### Kaise kaam karta hai?
1. Image YOLOv8 network mein jaati hai.
2. Network har possible jagah ke liye predict karta hai: box ki position, aur har class (COCO ki 80 classes) ka score.
3. **Confidence threshold = 0.30:** jin boxes ka score 30% se kam hai, wo hata do (weak predictions).
4. **NMS (Non-Maximum Suppression), IoU = 0.50:** ek hi gaadi par kai overlapping boxes aa jaate hain. NMS sabse achha box rakhta hai aur baaki hata deta hai.
   - **IoU (Intersection over Union)** = dono boxes ka common area ÷ dono ka total area. IoU 1 = bilkul same box, IoU 0 = koi overlap nahi.
5. **Class filter:** COCO model 80 cheezein pehchanta hai (insaan, kutta, kursi...). Humein sirf 4 chahiye. Class ke **naam** se match kiya:
   ```python
   self.class_map = {idx: name for idx, name in self.model.names.items()
                     if name in config.VEHICLE_CLASSES}
   self.class_ids = sorted(self.class_map)   # COCO mein: [2, 3, 5, 7]
   ```
   Naam se match kyun kiya, number se kyun nahi? Kyunki COCO model mein car ka number 2 hai, lekin humare VisDrone model mein car ka number 0 hai. Naam dono mein "car" hai, isliye **same code dono models ke saath kaam karta hai**.
6. Har result ko ek simple `Detection` object mein rakha: `box`, `confidence`, `category`, `track_id`.

### Do models kyun?
| Model | Kab use karein | File |
|---|---|---|
| **YOLOv8s** (COCO pretrained) | Road-level video (default) | `models/yolov8s.pt` (pehli baar chalane par apne aap download) |
| **YOLOv8n** (VisDrone par fine-tuned) | Drone video | `models/yolov8n_visdrone_vehicles.pt` (training ke baad banega) |

### Fine-tuning (`src/train.py`)
- **Kya hai?** COCO par trained model ko VisDrone data par thoda aur train karna.
- **Kyun?** COCO model ne zyada tar zameen se li gayi photos dekhi hain. Drone se gaadi upar se, chhoti aur alag shape mein dikhti hai. Fine-tuning se model ye naya view seekh leta hai.
- **Transfer learning:** zero se train karne ki jagah pehle se trained model se start kiya. Model ko already pata hai ki "gaadi jaisa kuch kaisa dikhta hai", isliye kam data aur kam time mein achha result aata hai.
- **Settings (GTX 1650, 4 GB ke hisaab se):**
  | Setting | Value | Kyun |
  |---|---|---|
  | model | yolov8n | Sabse chhota, 4 GB GPU mein fit hota hai |
  | imgsz | 640 | Standard size, memory ke andar |
  | batch | 8 | Ek baar mein 8 images. Zyada rakha to "out of memory" |
  | workers | 2 | Windows par zyada workers se problems aati hain |
  | patience | 10 | 10 epochs tak improvement na ho to training khud ruk jaayegi (early stopping) |
- Training ke baad `best.pt` ko `models/yolov8n_visdrone_vehicles.pt` mein copy kiya jaata hai, aur val set par evaluate hota hai.
- Ultralytics **asli** Precision, Recall, mAP50 aur mAP50-95 batata hai:
  - **Precision:** jo detect kiya, usme se kitna sahi tha
  - **Recall:** jo asli gaadiyaan thi, usme se kitni pakdi
  - **mAP50:** IoU 0.5 par average precision (main detection metric)
  - **mAP50-95:** IoU 0.5 se 0.95 tak ka average (zyada strict metric)

### Kaise chalayein?
```powershell
# Ek frame par detection test
python src/detection.py --source input/vehicles.mp4 --frame 100

# Fine-tuning (lagbhag 1-2 ghante, estimate)
python src/train.py --epochs 20
python src/train.py --resume          # beech mein ruk jaaye to
python src/train.py --batch 4         # "CUDA out of memory" aaye to
```

### Expected output
- Detection: console par `Detected N vehicles: {...}`, aur image `results/detection_test.jpg`
- Training: `results/training/yolov8n_visdrone_vehicles/` (graphs, `results.csv`), aur `models/yolov8n_visdrone_vehicles.pt`

### Testing
_Abhi test nahi kiya. Run karne ke baad detection result aur training ke metrics (`results.csv` se) yahan likhna. Jo number khud measure nahi kiya, wo mat likhna._

### Kya seekha?
- Confidence threshold, NMS aur IoU decide karte hain ki kaunse boxes bachenge.
- Transfer learning se chhote GPU par bhi achha model ban sakta hai.

---

## 5. Module D: ByteTrack Tracking

### Kya kiya?
`src/tracking.py` mein `VehicleTracker` class banayi. Ye har gaadi ko ek **unique ID** deti hai jo video ke saare frames mein same rehti hai. Tracker ki settings `configs/bytetrack.yaml` mein hain.

### Kyun kiya?
YOLO har frame ko **alag-alag** dekhta hai. Use nahi pata ki frame 10 wali car aur frame 11 wali car **ek hi** car hai. Agar IDs na hon:
- Har frame mein detect hui car ko ginenge, to ek car 100 baar gin jaayegi.
- Pata nahi chalega ki kaunsi car line ke upar se neeche gayi.

Tracking yahi problem solve karta hai: "ye wahi gaadi hai, iska ID #7 hai."

### ByteTrack kyun?
- Synopsis mein approved hai.
- Tez hai: alag deep learning model nahi chahiye, sirf box position aur motion use karta hai.
- Iska special idea (low-confidence boxes ko bhi use karna) **chhupi hui gaadiyon (occlusion)** mein ID bachata hai, jo traffic mein bahut common hai.

### ByteTrack algorithm (simple steps)
1. **Predict:** har purane track ke liye **Kalman filter** predict karta hai ki agle frame mein wo kahan hoga, uski pichhli position aur speed se. (Jaise cricket mein ball ki speed dekh kar andaza lagate ho ki wo kahan girega.)
2. **Pehla matching (high confidence):** predicted tracks ko **confident detections** (score ≥ 0.25) se match karo, IoU ke basis par. Kaunsa track kis box se jude, ye **Hungarian algorithm** (`lap` library) decide karta hai: sabse best one-to-one jodi.
3. **Doosra matching (low confidence). Ye ByteTrack ka main idea hai:** jo tracks match nahi hue, unhe **weak detections** (score 0.1–0.25) se match karo. Weak detection aksar wo gaadi hoti hai jo aadhi kisi bus ke peeche chhupi hai. Doosre trackers inhe phenk dete hain. ByteTrack inhe use karta hai, isliye ID nahi tootti.
4. **Naya track:** jo strong detection kisi track se match nahi hui (score ≥ `new_track_thresh`), use **naya ID** milta hai.
5. **Lost track:** jo track match nahi hua, use `track_buffer = 30` frames (~1 second) tak yaad rakhte hain. Agar gaadi wapas dikh jaaye to purana ID hi milta hai. 30 frames ke baad track delete.

### Config (`configs/bytetrack.yaml`)
| Parameter | Value | Matlab |
|---|---|---|
| `track_high_thresh` | 0.25 | Isse upar = strong detection (pehla matching) |
| `track_low_thresh` | 0.1 | 0.1–0.25 = weak detection (doosra matching) |
| `new_track_thresh` | 0.25 | Naya ID banane ke liye minimum score |
| `track_buffer` | 30 | Khoya hua track kitne frames yaad rahe |
| `match_thresh` | 0.8 | Matching ki limit (cost = 1 − IoU) |
| `fuse_score` | True | Matching mein IoU ke saath confidence bhi jodo |

### Code logic
```python
result = d.model.track(frame, persist=True, tracker="configs/bytetrack.yaml", ...)
```
- `model.track()` = YOLO detection + ByteTrack, ek saath.
- **`persist=True` bahut important hai:** tracker ki memory frames ke beech bani rehti hai. Iske bina har frame par naye IDs ban jaayenge.

### Humara addition: class voting
YOLO kabhi ek hi gaadi ko ek frame mein "car" aur agle mein "truck" bol deta hai (class flicker). Isse galat category mein count ho sakta tha. Solution: har ID ke liye **confidence-weighted voting**. Jis class ke sabse zyada (confidence ke hisaab se) vote hain, wahi dikhao:
```python
self.class_votes[det.track_id][det.category] += det.confidence
det.category = self.class_votes[det.track_id].most_common(1)[0][0]
```
Ek kharab frame ab gaadi ki category nahi badal sakta.

### Kaise chalayein?
Tracking alag se nahi chalti, `src/main.py` ke andar chalti hai.

### Testing
_Abhi test nahi kiya. Output video mein check karna ki ek gaadi chalte hue apna `#ID` same rakhti hai ya nahi._

### Kya seekha?
- **Detection** batata hai "kya aur kahan". **Tracking** batata hai "time ke saath kaunsi wahi cheez hai".
- Kalman filter motion predict karta hai, Hungarian algorithm best matching karta hai.

---

## 6. Module E: Vehicle Counting (Virtual Line Crossing)

### Kya kiya?
`src/counting.py` mein `LineCounter` class banayi. Jab kisi gaadi ka **centre point** virtual line cross karta hai, gaadi count hoti hai. Count **category-wise** (car/motorcycle/bus/truck) aur **direction-wise** (in/out) alag rakha.

### Kyun kiya?
- Har frame ke detections ginoge to ek gaadi har frame mein gini jaayegi, matlab galat count.
- Sahi tareeka: **unique ID jab line cross kare, tab ek baar gino.** Bilkul road par lage sensor ki tarah.

### Algorithm
**Step 1: Line.** Point A se point B tak ek line. Default: frame ki 60% height par horizontal line. Apni line `--line x1 y1 x2 y2` se de sakte ho.

**Step 2: Point line ke kis side hai?** 2-D **cross product** se:
```python
def _cross(a, b, p):
    return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])
```
Result **positive** = line ke ek taraf, **negative** = doosri taraf, **zero** = line par.

**Step 3: Cross hua ya nahi?** Har gaadi ka pichhle frame ka centre aur is frame ka centre joda, to ek chhota segment (gaadi ka movement) banta hai. Agar ye segment line A–B ko **kaatta (intersect)** hai, to gaadi ne line cross ki.

Do segments tab intersect karte hain jab dono ke end points ek doosre ke **opposite sides** par hon:
```python
return (d1 * d2 < 0) and (d3 * d4 <= 0)
```
- `d1 * d2 < 0`: gaadi ka pichhla aur naya point line ke alag-alag side hain
- `d3 * d4 <= 0`: crossing A aur B ke **beech** hui, line ke imaginary extension par nahi

**Step 4: Direction.** Cross ke baad gaadi kis side hai, usse "in" ya "out" decide hota hai.

### Duplicate counting kaise roki?
| Problem | Code mein solution |
|---|---|
| Gaadi line ke paas aage-peeche hili (jitter) aur baar-baar cross kiya | `counted_ids` set: ek ID **sirf ek baar** count. Baaki crossings `ignored_repeat_crossings` mein gini jaati hain (sabut ke liye) |
| Ek frame ka galat detection line ke paas aaya | `min_track_frames = 3`: track kam se kam 3 frames tak dikhna chahiye |
| Category flicker (car ↔ truck) | Tracker ki majority voting (Module D) |
| ❌ **Abhi solve nahi:** ID switch (der tak chhupi gaadi ko tracker naya ID de de) | Double count ho sakta hai. Known limitation |

### Output
- `counter.counts` = `{"car": {"in": x, "out": y}, "bus": {...}, ...}`
- Total count, category totals, direction totals
- Event log: kis frame mein, kaunsa ID, kaunsi category, kis direction mein count hua

### Testing
_Abhi test nahi kiya. Simple manual check: pehle ~300 frames mein line cross karti gaadiyaan **haath se gino**, phir program ke count se compare karo. Accuracy = program count ÷ manual count. Ye asli evaluation hai._

### Kya seekha?
- Simple geometry (cross product) se line crossing detect ho jaati hai, koi heavy AI nahi chahiye.
- Tracking ID + "counted set" = double counting control.

---

## 7. Module F: Output Generation (Main Pipeline)

### Kya kiya?
`src/main.py` saare modules ko jodta hai: video padho → detect + track → count → draw → save.

### Kyun kiya?
User ko ek hi command se poora result chahiye. Saath mein results **dekhne** (video) aur **analyse** karne (JSON/CSV) layak hone chahiye.

### Har frame mein kya hota hai?
```python
tracked = tracker.update(frame)                      # YOLOv8 + ByteTrack
newly_counted = counter.update(tracked, frame_idx)   # line crossing check
draw_detections(frame, tracked)                      # boxes, IDs, categories
draw_overlay(frame, counter, line_color, ...)        # line + live count panel
writer.write(frame)                                  # output video mein likho
```

### Video par kya dikhega?
- Har category alag rang ka **bounding box**: car hara, motorcycle neela, bus orange, truck purple
- **Label:** `#ID category confidence`, jaise `#12 car 0.87`
- **Counting line:** laal, aur jab koi gaadi count ho to kuch frames ke liye **hari** ho jaati hai
- **Upar-left panel:** Total count, har category ka count, In/Out, frame number, FPS
- Text size video resolution ke hisaab se automatically adjust hota hai (test video 4K hai)

### Output files
| File | Kya hai |
|---|---|
| `output/<video>_counted.mp4` | Processed video |
| `results/<video>_summary.json` | Total/category/direction counts, unique IDs, roke gaye repeat crossings, FPS, processing time |
| `results/<video>_events.csv` | Har counted gaadi ki ek row |
| `results/<video>_frame_XXXXX.jpg` | Video ke 4 snapshots (report/PPT ke liye) |

### Commands
```powershell
.venv\Scripts\activate
python src/main.py --source input/vehicles.mp4 --max-frames 300   # quick test
python src/main.py --source input/vehicles.mp4                    # poora video
python src/main.py --source input/vehicles.mp4 --show             # live window, q dabao band karne ke liye
python src/main.py --source input/vehicles.mp4 --line 0 1500 3840 1500   # apni line
python src/main.py --help                                         # saare options
```

### Test video
`input/vehicles.mp4`: Roboflow Supervision ka sample highway traffic video (road-level, 35 MB). Source: `https://media.roboflow.com/supervision/video-examples/vehicles.mp4`. Ye sirf pipeline test karne ke liye hai, training ke liye nahi.

### Testing
_Abhi test nahi kiya. Run karne ke baad end mein jo "RESULT" block print hota hai, use yahan copy karna, aur snapshot images ke paths likhna._

---

## 7A. Module G: Number Plate Recognition (ANPR)

### Kya kiya?
Har counted gaadi ka number plate dhoondh kar padhna:
1. `src/plate_detection.py`: har vehicle box ke andar plate ki jagah dhoondhna.
2. `src/ocr.py`: plate image ko saaf karna, PaddleOCR PP-OCRv4 se padhna, text ko theek karna, aur kai frames ke readings par voting karke ek final plate number dena.
3. `src/main.py --enable-plates`: ye sab pipeline mein jud gaya. Video par plate box (peela) + plate text (safed badge), CSV mein `plate_number` column.

### Kyun kiya?
Synopsis ka doosra hissa "Number Recognition" hai. Sirf count se pata chalta hai kitni gaadiyan gayi; plate number se pata chalta hai **kaunsi** gaadi gayi (toll, challan, parking, security ke liye zaroori).

### Plate gaadi ke box ke andar hi kyun dhoondhi, poore frame mein kyun nahi?
- Chhota area → tez.
- Kam galti: sign board, dukaan ke board, building par likha text ignore ho jaata hai.
- Plate apne aap gaadi ke `track_id` se jud jaati hai, isliye voting aur CSV mein likhna aasaan.

### Plate localization ke 2 mode
| Mode | Kab | Kaise |
|---|---|---|
| `yolo` | `models/yolov8n_plate.pt` maujood ho | YOLOv8 plate model har vehicle crop mein plate box deta hai (sabse accurate) |
| `heuristic` | model abhi train nahi hua (abhi yahi chal raha hai) | OpenCV steps (neeche) |

**Heuristic steps (simple words):** plate = safed patti jisme kaale akshar hain, aur aksharon mein bahut saari **khadi (vertical) edges** hoti hain.
1. Gaadi ka sirf neeche wala 60% hissa lo (plate chhat par nahi hoti).
2. Bilateral filter: noise hatao par edges bachao.
3. Blackhat morphology: safed background par kaale text ko ubhaaro.
4. Sobel-x: vertical edges nikalo.
5. Wide closing kernel: paas-paas ke aksharon ko ek blob mein jodo.
6. Otsu threshold → contours → sirf plate jaise shape wale (width/height 2.0–7.0, area crop ka 0.5%–15%) rakho, aur jisme sabse zyada edge "syahi" ho wo chuno.
7. 5% padding ke saath crop karo taaki kinaare ke akshar na katein.

### OCR (`src/ocr.py`)
- **Preprocessing:** chhoti plate ko height 48 px tak bada karo (INTER_CUBIC), grayscale → **CLAHE** (local contrast, shadow/glare/raat mein madad) → halka sharpen → wapas 3-channel (PaddleOCR ko 3 channel chahiye).
- **PaddleOCR PP-OCRv4:** PaddleOCR 3.x mein default PP-OCRv5 hai, isliye `ocr_version="PP-OCRv4"` diya. `device="cpu"`, kyunki GTX 1650 ka 4 GB VRAM YOLO ke liye chahiye aur plate crops chhote hote hain. Do line wali plates mein lines ko upar se neeche jodte hain.
- **Lazy import:** paddle tabhi import hota hai jab pehli plate padhni ho. Isliye tests aur baaki pipeline PaddleOCR ke bina bhi chalti hai. Install na ho to `main.py` ek warning deta hai aur sirf plate boxes banata hai, crash nahi hota.

### Text cleaning (`clean_plate_text`)
- Uppercase, sirf A–Z aur 0–9 rakho, "IND" hatao, 4 se kam akshar ho to reject.
- Indian format: `^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$` (jaise MH12AB1234) aur BH series `^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$`.
- OCR aksar milte-julte akshar galat padhta hai (O↔0, I↔1, S↔5, B↔8, Z↔2, G↔6). Format ke hisaab se jahan digit hona chahiye wahan digit, jahan letter wahan letter bana dete hain. Kai options fit hon to **sabse kam badlaav** wala chunte hain.
- Format match ho to +0.1 bonus. Doosre format ki plate reject nahi hoti (bonus 0), kyunki video mein bahar ki plates bhi ho sakti hain.

### Voting (`TrackPlateStabilizer`) — kyun?
Ek frame ka OCR ek-aadh akshar galat padh sakta hai. Ek hi gaadi kai frames mein dikhti hai, to har reading ka score (confidence + bonus) us text ke khaate mein jodte hain. Jiska total sabse zyada, wahi final plate. Kam se kam 2 readings chahiye. Jab ek text ke 3+ readings hon aur 80%+ votes uske hon, to track "locked" ho jaata hai aur us gaadi par OCR band (CPU bachta hai). OCR har 3rd frame par hi chalta hai (`OCR_EVERY_N_FRAMES`).

### CSV mein plate baad mein kyun bharte hain?
Gaadi line cross karte waqt door ho sakti hai aur plate tab tak padhi na gayi ho. Isliye video khatam hone par har counted gaadi ke event mein uski **final voted plate** `update_plate()` se bhar dete hain.

### Commands
```powershell
pip install paddlepaddle "paddleocr>=3.0,<4"                          # sirf pehli baar
python -c "import paddle; paddle.utils.run_check()"                  # install check
python src/plate_detection.py --source input/vehicles.mp4 --frame 50 # plate boxes + crops
python src/ocr.py --image results/plate_crops/<crop>.jpg              # ek plate padho
python src/main.py --source input/vehicles.mp4 --enable-plates --max-frames 300
python tests/test_plate_ocr.py
```

### Testing
- `tests/test_plate_ocr.py`: **19/19 pass** (text cleaning, preprocessing, voting, synthetic image par heuristic plate finder).
- `tests/test_counting.py`: **9/9 pass** (2 naye plate tests ke saath).
- 15-frame smoke run `--enable-plates` (PaddleOCR install nahi tha): pipeline poori chali, heuristic ne ek car ki plate sahi pakdi, CSV mein `plate_number` column aaya, OCR warning ke saath band raha.
- **PaddleOCR install (2026-12-04):** Python 3.13.3 par `paddlepaddle 3.3.1` + `paddleocr 3.8.0` install ho gaye, `paddle.utils.run_check()` → "PaddlePaddle works well on 1 CPU". Side effect: numpy 2.5.4 → 2.3.5 aur `opencv-contrib-python 4.10` aa gaya (cv2 ab 4.10). Iske baad bhi torch GPU, YOLO aur pipeline theek chale.
- **Error aaya aur fix hua ⚠️:** pehli OCR run par crash: `NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support` (Paddle 3.3 ka CPU oneDNN backend). Fix: `PaddleOCR(..., enable_mkldnn=False)`.
- **Ek-ek crop par OCR (frame 50, 200, 400 ke 7 heuristic crops):** sirf 2 crops mein poori plate thi. "3AE 6211" → `3AE6211` (conf 0.92) **sahi**. Doosri plate (`7A1 3432` jaisi, chhoti/blur) → sirf "7" padha, reject hua. Baaki 5 crops (tyre, blur patch) par OCR ne kuch nahi padha → sahi reject. Ek crop ~0.03–0.45 sec (CPU).
- **300-frame run `--enable-plates` (asli OCR ke saath):** total 6 count (car 5, truck 1; in 4, out 2), 15 unique IDs, `plates_read` = 2, avg **5.57 FPS**. Padhi gayi plates: track 4 → `6217`, track 11 → `8938SAN`. Dono **galat/adhoori lag rahi hain**.
- **Kya seekha:** OCR khud theek padhta hai jab crop mein poori, saaf plate ho. Kamzori plate **dhoondhne** (heuristic) mein hai: kabhi poori chhoti car ko plate maan leta hai, truck ki plate miss karta hai. 4K highway video mein plates bahut chhoti hain. Fix = plate YOLO model (70% milestone).
- **Pending:** labelled plate set par OCR accuracy, plate YOLO model.

### Limitations
- Heuristic chhoti, tedhi, gandi ya door ki plates miss karta hai → plate YOLO model (70% milestone) chahiye.
- Test video European highway ka hai; Indian format correction wahan kaam nahi aayega (plate jaisi padhi waisi rakhi jaati hai).
- OCR CPU par hai, isliye `--enable-plates` se FPS kam hoga.

### Kya seekha?
- Bade problem ko chhote steps mein todna: localize → clean → read → vote.
- Ek frame par bharosa nahi, kai frames ki voting se result stable hota hai (class voting jaisa hi idea).

---

## 8. Files ki list

| File | Kaam |
|---|---|
| `src/config.py` | Saari settings ek jagah: paths, classes, colours, thresholds |
| `src/detection.py` | YOLOv8 detector + boxes draw karna |
| `src/tracking.py` | ByteTrack tracking + class voting |
| `src/counting.py` | Line-crossing counter |
| `src/plate_detection.py` | Vehicle box ke andar number plate dhoondhna |
| `src/ocr.py` | Plate OCR (PP-OCRv4), text cleaning, plate voting |
| `src/main.py` | Poori pipeline (yahi chalana hai) |
| `tests/test_counting.py`, `tests/test_plate_ocr.py` | Unit tests (video/GPU ke bina) |
| `src/prepare_dataset.py` | VisDrone conversion + inspection |
| `src/train.py` | Fine-tuning + validation |
| `configs/bytetrack.yaml` | Tracker settings |
| `requirements.txt` | Libraries ki list |
| `.gitignore` | Badi files (dataset, videos, weights) git mein na jaayein |
| `README.md` | Project overview + setup |
| `CHANGELOG.md` | Kya-kya badla |
| `PROJECT_PROGRESS_AND_LEARNING_NOTES.md` | Ye file |

**Settings `config.py` mein alag kyun rakhi?** Agar threshold ya path badalna ho to sirf ek file badlo, poore code mein dhoondhna nahi padega. Code clean rehta hai.

---

## 9. Current Limitations (abhi ki kamiyaan)

1. Koi bhi module abhi end-to-end run nahi hua (testing pending).
2. VisDrone model abhi train nahi hua. Tab tak drone video par COCO model chalega, jo chhoti top-down gaadiyon par kamzor hai.
3. Lambe occlusion ke baad ID switch hone par double count ho sakta hai.
4. Default horizontal line har camera angle ke liye sahi nahi. `--line` se adjust karo.
5. Abhi koi drone test video nahi hai (VisDrone-DET mein sirf alag-alag images hain, video nahi).
6. Low light ke liye CLAHE enhancement abhi nahi joda (agla milestone).
7. Number plate: heuristic plate finder kamzor hai (galat jagah box, chhoti plates miss), isliye is video par padhi gayi plates zyada tar galat hain. Plate YOLO model abhi train nahi hua.

---

## 10. Next Tasks

**Abhi (student khud karega):**
1. `python src/prepare_dataset.py` chalao. Report ke numbers Module B mein likho.
2. `python src/detection.py` chalao. Result Module C mein likho.
3. `python src/main.py --max-frames 300` chalao. RESULT block Module F mein likho, aur manual count se compare karo.
4. `python src/train.py --epochs 20` chalao. Val mAP50 / mAP50-95 Module C mein likho.
5. ✅ PaddleOCR install + 300-frame plate run ho gaya (results Module G / 7A mein).

**30% → 50%:**
1. CLAHE preprocessing (low-light video ke liye)
2. Drone test video (VisDrone-VID) par COCO vs fine-tuned model compare karna
3. Count accuracy check (program vs manual count)
4. Plate YOLO model ke liye dataset chunna (CCPD / Indian plates; license + size check karke)

---

## 11. Viva ke liye important sawaal-jawaab

**Q: YOLO ka full form kya hai aur ye fast kyun hai?**
A: You Only Look Once. Ye single-stage detector hai: image ko ek hi baar network se pass karke saare boxes aur classes predict karta hai. Two-stage detectors (Faster R-CNN) pehle regions dhoondhte hain phir classify karte hain, isliye slow hain.

**Q: NMS kya hai?**
A: Non-Maximum Suppression. Ek object par kai overlapping boxes aate hain. NMS sabse high confidence wala box rakhta hai aur jo boxes usse zyada overlap (IoU > 0.5) karte hain unhe hata deta hai.

**Q: IoU kya hai?**
A: Intersection over Union = do boxes ka common area ÷ dono ka combined area. 0 se 1 ke beech hota hai.

**Q: ByteTrack baaki trackers (jaise SORT) se kaise alag hai?**
A: SORT sirf high-confidence detections use karta hai. ByteTrack low-confidence detections ko bhi doosre matching step mein use karta hai, isliye aadhi chhupi gaadiyon ka ID bhi bana rehta hai.

**Q: Kalman filter kya karta hai?**
A: Object ki pichhli position aur speed se predict karta hai ki wo agle frame mein kahan hoga. Phir prediction ko naye detection se match karte hain.

**Q: Hungarian algorithm kya hai?**
A: Assignment problem solve karta hai: N tracks aur M detections mein se best one-to-one jodi banata hai, taaki total cost (1 − IoU) minimum ho.

**Q: Double counting kaise roki?**
A: (1) Har ID sirf ek baar count hoti hai (`counted_ids` set). (2) Track kam se kam 3 frames purana hona chahiye. (3) Category ke liye majority voting. Limitation: ID switch hone par double count ho sakta hai.

**Q: Line crossing kaise detect karte ho?**
A: Gaadi ke pichhle aur current centre point se ek segment banate hain. Cross product se check karte hain ki ye segment counting line ko kaatta hai ya nahi.

**Q: Transfer learning kya hai?**
A: Pehle se bade dataset (COCO) par trained model ko apne dataset (VisDrone) par aage train karna. Kam data aur kam time mein achha model ban jaata hai.

**Q: Van ko car mein kyun merge kiya?**
A: Synopsis mein sirf 4 classes hain, aur traffic counting mein van ko normally car gina jaata hai. COCO mein bhi alag van class nahi hai.

**Q: mAP kya hai?**
A: mean Average Precision. Har class ki Average Precision (precision-recall curve ke neeche ka area) ka average. mAP50 = IoU 0.5 par, mAP50-95 = IoU 0.5 se 0.95 tak ka average.

**Q: GPU kyun chahiye?**
A: Neural network mein bahut saari matrix multiplications hoti hain. GPU hazaaron calculations parallel karta hai, isliye CPU se kai guna tez hai.

**Q: ANPR kya hai aur humare project mein kaise kaam karta hai?**
A: Automatic Number Plate Recognition. Pehle gaadi detect hoti hai, phir uske box ke andar plate dhoondhte hain, phir PaddleOCR plate ka text padhta hai, aur kai frames ki voting se final plate number milta hai.

**Q: PP-OCRv4 kya hai?**
A: PaddleOCR ka OCR system. Isme do model hote hain: text detection (text kahan hai) aur text recognition (kya likha hai). Ye halka aur tez hai, isliye CPU par bhi chal jaata hai.

**Q: OCR CPU par kyun, GPU par kyun nahi?**
A: GTX 1650 mein sirf 4 GB VRAM hai jo YOLOv8 + tracking ke liye chahiye. Plate crops bahut chhote hote hain, to CPU par OCR jaldi ho jaata hai. Aur OCR har 3rd frame par hi chalta hai.

**Q: CLAHE kya hai?**
A: Contrast Limited Adaptive Histogram Equalization. Image ko chhote tiles mein baant kar har tile ka contrast badhata hai, aur limit lagata hai taaki noise zyada na badhe. Shadow, glare aur raat wali plates par madad karta hai.

**Q: Ek hi frame ka OCR result kyun use nahi kiya?**
A: Ek frame mein blur ya glare se akshar galat padh sakta hai (jaise 8 ki jagah B). Kai frames ki readings par voting karne se jo text sabse zyada baar aur zyada confidence se aaya, wahi chunte hain.

**Q: Plate model abhi train kyun nahi kiya?**
A: 30% milestone mein pipeline poori banani thi. Tab tak OpenCV heuristic se plate dhoondhte hain. 70% milestone mein public plate dataset par yolov8n fine-tune karke `models/yolov8n_plate.pt` banayenge; code apne aap us model par switch ho jayega.
