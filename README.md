# SafeSleep

SafeSleep is a student prototype that watches a sleeping infant through a camera and warns when something looks dangerous: the infant is on its stomach, the face is covered or out of sight, or a pillow, loose blanket, stuffed toy or bumper is near the infant. A live monitor shows the video with warnings, and a parent web app adds live viewing, a sleep log and a feeding estimate.

> **Not a medical device.** This is a student machine-learning project. It must never replace safe-sleep practice (baby on its back, bare firm crib, no loose bedding) or adult supervision.

## How it works

```
camera frame
 ├── Model B  objects detector (YOLOv8s) ──> infant box + pillow / loose_blanket / stuffed_toy / bumper
 ├── Model C  face + baby detector (YOLOv8n, optional) ──> is a face visible? (infant box if B finds none)
 │                       infant crop ──> Model A  posture: YOLOv8s-cls + CLIP ViT-L/14, averaged
 │                                                back / side / stomach / face_covered
 ▼
 per-frame judgement (DANGER / WARNING / OK / NO_BABY) ──> time-window rules ──> OK / WARNING / ALARM
```

If neither detector finds the infant, a COCO `person` detector is the last fallback.

| Rule ([config.yaml](config.yaml)) | Condition in a frame | Result |
| --- | --- | --- |
| `danger_seconds: 3` | stomach probability ≥ 0.35, or face covered ≥ 0.45 | **ALARM** (beeps) |
| `face_missing_seconds: 5` | infant found but no face visible (needs Model C) | **ALARM** (beeps) |
| `warning_seconds: 3` | hazard object within 15% of the infant box | WARNING |

A rule fires when at least 60% of the frames in its window meet the condition and clears when the share falls below 20%, so a single bad frame never alarms. With a steady dangerous view, the alarm sounds about 1.8 seconds after the danger starts. An empty bed stays quiet.

The posture models, objects detector and evaluation come from the [cs113062273-bot](https://github.com/cs113062273-bot/safesleep) branch. The face + baby detector with infrared-style training, the time-window rule design and the parent web app come from Gavin (許維恆) in [gavin960227-afk/safesleep](https://github.com/gavin960227-afk/safesleep).

## Results

All figures are per photo, before the time window.

### Held-out test split

| Evaluation | Result |
| --- | --- |
| Posture ensemble on 49 real photo crops (back, side, stomach) | 33/49 correct (67.3%) |
| Stomach photos judged DANGER, trained detector alone (reference) | 11/13 (84.6%) |
| Back or side photos judged DANGER, trained detector alone (reference) | 9/36 (25.0%) |
| Stomach photos judged DANGER, with the COCO fallback the live app uses | 12/13 (92.3%) |
| Back or side photos judged DANGER, with the COCO fallback | 10/36 (27.8%) |
| Objects detector on 255 test images | mAP50 0.644, mAP50–95 0.426 |

The CLIP head is fitted on the training split only. The test split has AI-assigned posture labels pending human review. Face-covering examples were made digitally.

### External photos

42 photos of sleeping infants were collected by early-childhood education students. They played no part in training or threshold selection. The photos are not distributed. [data/external/labels.csv](data/external/labels.csv) holds the posture and visible hazard objects for each photo, keyed by SHA-256. The set has 16 back, 10 side and 16 stomach photos. Six photos have an unclear posture and are marked `ambiguous`. The labels are AI-assigned and pending human review. Several photos are screenshots or reposts, so lighting, framing and resolution vary widely.

| External evaluation (42 photos) | Trained detector alone | With COCO fallback (live app) |
| --- | ---: | ---: |
| Infant found | 32/42 | 41/42 |
| Stomach photos judged DANGER | 6/16 | 10/16 |
| Back or side photos judged DANGER | 3/26 | 3/26 |
| Posture correct, among photos where the infant was found | 18/32 | 26/41 |

Without the six ambiguous photos, the live-app setting flags 9/13 stomach photos and 3/23 back or side photos. Per-photo results are in [results/external.csv](results/external.csv) and [results/external_fallback.csv](results/external_fallback.csv).

These photos show three weaknesses that the test split did not:

- **Finding the infant.** The objects detector missed the infant in 10 of 42 photos, including 4 stomach photos. The COCO fallback recovers almost all of them. Before this evaluation, the fallback path in `config.yaml` pointed to a missing file, so the live app silently ran without it. The path is now fixed.
- **Side sleeping.** 6 of 9 side photos were classified as back. Side sleeping is not an alarm condition by default, so these errors do not cause missed alarms, but `side_is_warning: true` would not work reliably.
- **Bed objects.** Counting a class as found if the detector reports it anywhere in the photo, the detector found pillows in 5 of 18 photos, stuffed toys in 4 of 8, loose blankets in 1 of 17 and bumpers in 0 of 5. Hazard warnings on real home photos are therefore unreliable.

### Face + baby detector (Model C)

Gavin reported these validation results. The weights are not in this repository, so this branch has not reproduced them, and the face rule stays off until `models/face_baby_det_v5/weights/best.pt` is present.

| Validation set | Result |
| --- | --- |
| 40 images (20 photos, each in colour and grayscale) | mAP50 0.80, recall 0.72 |
| 20 simulated dark infrared images | mAP50 0.64, recall 0.69 |

The infrared images are converted colour photos, not real night-vision footage.

## Set up

The reference runs used Windows x64, Python 3.13.5, PyTorch 2.6.0 with CUDA 12.4, Ultralytics 8.4.219 and an NVIDIA RTX 4070 SUPER. Run every command from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python src/check_env.py              # CUDA available: True
python tests/test_alarm_logic.py     # alarm rules, no models or camera needed
```

For a CPU setup, use the PyTorch `https://download.pytorch.org/whl/cpu` index, set `device: cpu` in [config.yaml](config.yaml), and append `--device cpu` to the training and evaluation commands. CPU inference and new training runs can give different numbers. The first CLIP run downloads the pretrained ViT-L/14 checkpoint.

## Run

```powershell
python main.py                                     # webcam 0
python main.py --source clip.mp4 --save out.mp4    # video file
python main.py --source photo.jpg                  # one photo, saves photo_out.jpg
python src/webapp.py                               # parent web app at http://127.0.0.1:8000
python src/webapp.py --no-camera                   # website only, no models needed
```

`main.py` options: `--stride N` processes every Nth frame on a slow PC, `--no-show` hides the window, `--no-sound` turns off the beep, and `--config` selects another config file. Press `q` to quit. One frame with the objects detector and posture ensemble takes about 0.1 seconds on the reference GPU.

The web app adds a login, the infant's profile, live video with the same warnings, a 7-day sleep log, and sleep and hunger estimates. Monitoring starts once a parent logs in. [WEBAPP.md](WEBAPP.md) describes every option and feature. The site uses plain HTTP, so keep it on your home network.

Models are loaded from the paths in [config.yaml](config.yaml). Model C and the COCO fallback are optional. If either file is missing, the app prints a notice and runs without it.

## Reproduce the experiments

### Restore the fixed datasets

```powershell
python src/restore_datasets.py
```

The command downloads from the recorded image hosts without a Roboflow login, checks decoded pixel hashes, and restores labels, splits, crops and digitally generated overlays. Use `--dataset posture` or `--dataset objects` to restore one dataset. Nine Wikimedia files that could not be retrieved in their original versions come from the [snapshot release](https://github.com/cs113062273-bot/safesleep/releases/tag/repro-data-v1), which includes source pages, license links and credits.

| Dataset | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| Posture (photo crops plus simulated face covering) | 433 (323 + 110) | 73 (48 + 25) | 74 (49 + 25) |
| Object detection | 2,035 | 259 | 255 |

[Source URLs and credits](data/sources.csv) record the Wikimedia Commons and Openverse photos. [Snapshot manifests](data/snapshot) fix the selected images, box annotations, crop coordinates, split memberships and pixel hashes. The pillow and stuffed-toy annotations from [Open Images](https://storage.googleapis.com/openimages/web/download.html) are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Many baby and blanket boxes were generated by YOLO-World. Baby photos are grouped by source author across splits, and generated overlays stay with their source crops.

### Train and evaluate

```powershell
python src/train_posture.py --model yolov8s-cls.pt --name posture_s --epochs 100 --imgsz 256 --batch 32
python src/train_objects.py --model yolov8s.pt --data data/objects2/data.yaml --name objects_v2 --epochs 60 --imgsz 640 --batch 8
python src/posture_clip.py fit
python src/eval_ensemble.py
python src/evaluate_pipeline.py --split test                 # add --fallback for the live-app setting
python src/evaluate_external.py --images path\to\photos      # add --fallback for the live-app setting
yolo detect val model=models/objects_v2/weights/best.pt data=data/objects2/data.yaml split=test imgsz=640 batch=16 device=0 workers=0
```

Training uses seed 42. The evaluation scripts accept `--predictions path.csv` to export per-image results. Both pipeline evaluations leave Model C out, so their figures do not depend on it.

The checkpoints behind the reference figures have these SHA-256 checksums:

| Checkpoint path | SHA-256 |
| --- | --- |
| `models/posture_s/weights/best.pt` | `b7919152d4b9f0311f8231eb98128b2d2c4ac56384b552ba580bdfdfd484690c` |
| `models/objects_v2/weights/best.pt` | `87e8c7f518b443ff39c016bcf8615c7ef214a28d228dff6ca50b1c909fa344f6` |

### Face + baby detector

This detector trains on Roboflow exports in YOLOv8 format, unzipped into `data/raw/roboflow_face/` with the labels `baby`, `open eye`, `close eye` and `nose`. Ask Gavin for access to the Roboflow workspace. The face box is computed from the eye and nose labels.

```powershell
python src/make_face_dataset.py --keep-negatives --keep-baby
python src/train_objects.py --data data/face/face.yaml --name face_baby_det_v3 --epochs 50 --batch 16
python src/train_face_baby_v4_ir.py      # adds grayscale copies
python src/train_face_baby_v5_hardir.py  # adds dark, blurry, noisy copies; writes models/face_baby_det_v5
```

Run the steps in order. Each step reads the previous weights from `models/`.

## Known limits

- Results come from still photos. Real night-vision footage and real face covering have not been evaluated.
- The external photos show that infant detection, side posture and bed-object detection drop on real home photos (see [External photos](#external-photos)).
- If a blanket hides the whole infant, the detectors may lose both the body and the face. The rules then treat the bed as empty and stay quiet.
- The face rule can raise false alarms when a back- or side-sleeping infant turns the face away. Its rate has not been measured.

## Project structure

```
main.py                      live monitor (camera, video or photo)
config.yaml                  model paths, thresholds, alarm timing
src/pipeline.py              detectors + posture ensemble for one frame
src/alarm_logic.py           per-frame judgement + time-window rules
src/alarm.py                 beeper
src/webapp.py                parent web app server and API
src/monitor_service.py       camera thread for the web app
src/sleep_routine.py, hunger.py, web_store.py, web/   sleep log, hunger estimate, database, pages
src/restore_datasets.py      rebuild the fixed datasets
src/train_*.py, posture_clip.py, make_face_*.py       training
src/evaluate_*.py, eval_ensemble.py                   evaluation
data/LABELING_GUIDE.md       class definitions
data/external/labels.csv     external photo labels (photos not included)
results/                     per-image predictions behind the figures above
tests/                       alarm-rule tests
```

Photos, videos, weights and the web app database are Git-ignored.

## Credits and licenses

- Photos: Wikimedia Commons and Openverse, with per-photo sources and credits in [data/sources.csv](data/sources.csv).
- Pillow and stuffed-toy boxes: [Open Images](https://storage.googleapis.com/openimages/web/download.html), CC BY 4.0.
- Face + baby training data: Roboflow projects, CC BY 4.0 according to their exports.
- Detectors and classifiers are built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0), and the posture ensemble uses OpenAI CLIP. Check the [Ultralytics license terms](https://www.ultralytics.com/license) before distributing this project.
