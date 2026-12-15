# SafeSleep: Infant Sleep Safety Monitor

A camera watches a sleeping baby and raises an alarm when something looks dangerous: the face is no longer visible, the sleeping posture is unsafe, or there is a pillow on the bed. Three fine-tuned YOLOv8 models look at each frame, and time-based rules decide when to warn. A small web app lets parents watch the live video and keep a sleep and feeding log.

Final project by Gavin (許維恆) and team.

> **Not a medical device.** This is a student machine-learning project. It must never replace safe-sleep practice (baby on its back, bare firm crib, no loose bedding) or adult supervision. Do not rely on it to protect a real infant.

## How it works

```
camera / video
   ├── face + baby detector ──> is a face visible? where is the baby?
   │                                └── baby crop ──> posture classifier
   └── pillow detector ───────> is there a pillow?
                     │
                     ▼
        alarm rules over time ──> OK / WARNING / ALARM
```

If no baby box is found, the posture classifier gets the full frame.

| Model | Type | Classes |
|---|---|---|
| Face + baby | YOLOv8n detection | `face`, `baby` |
| Pillow | YOLOv8n detection | `pillow` |
| Posture | YOLOv8n classification | `dangerous`, `safe`, `warning` (temporary, see [Status](#status-and-results)) |

### Alarm rules

A rule fires when its condition is true in at least 80% of the frames in its time window, so one bad frame doesn't trigger it.

| Condition | Default time | Level |
|---|---|---|
| No face visible | 5 s (`--hold`) | **ALARM** (beeps) |
| `dangerous` posture | 5 s (`--hold`) | **ALARM** (beeps) |
| `warning` posture | 5 s (`--hold`) | WARNING |
| Pillow visible | 1 s (`--pillow-hold`) | WARNING |

We prefer false alarms over missed dangers, so recall matters more than precision.

## Setup (Windows, PowerShell)

You need 64-bit Python 3.10 to 3.12 (developed on 3.11). An NVIDIA GPU is recommended. The training scripts use `device=0` (the GPU); change it to `"cpu"` if you have none.

**1. Clone the project and create a virtual environment**

```powershell
git clone https://github.com/gavin960227-afk/safesleep.git
cd safesleep
python -m venv .venv
.venv\Scripts\activate
```

If activation is blocked, run this once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**2. Install PyTorch first.** Pick the command for your machine at https://pytorch.org, for example:

```powershell
# NVIDIA GPU (CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

```powershell
# CPU only
pip install torch torchvision
```

**3. Install the other packages**

```powershell
pip install ultralytics opencv-python numpy pyyaml matplotlib
```

> Don't use `pip install -r requirements.txt` on a GPU machine for now. That file pins a different PyTorch version, so it would replace the CUDA build from step 2.

**4. Check the installation**

```powershell
python src/check_env.py      # CUDA available: True (False on a CPU-only install)
python src/alarm_logic.py    # alarm self-test, needs no models or camera
```

### Model weights

The trained weights are **not in this repository**. Ask Gavin for the three `best.pt` files and put them here (create the folders), or train your own and pass their paths with the flags below:

| File | Flag |
|---|---|
| `runs/detect/model/face_baby_det_v5/weights/best.pt` | `--face-model` |
| `runs/detect/model/pillow/weights/best.pt` | `--pillow-model` |
| `runs/classify/model/posture_test_model/weights/best.pt` | `--posture-model` |

## Run

Run everything from the project root.

### Live monitor

```powershell
python src/main.py                                                # webcam 0
python src/main.py --source path\to\video.mp4 --save out.mp4      # video file, save the result
```

Press `q` in the video window to quit.

| Flag | Default | Meaning |
|---|---|---|
| `--source` | `0` | Camera number or path to a video |
| `--face-conf` / `--pillow-conf` / `--posture-conf` | 0.25 / 0.30 / 0.60 | Minimum confidence for each model |
| `--hold` / `--pillow-hold` | 5 / 1 | Seconds before the rules fire |
| `--stride` | 1 | Process every Nth frame (raise it on a slow PC) |
| `--save` | off | Write the annotated video to this path |
| `--no-show` / `--no-sound` | off | No window / no beep |

### Parent web app

```powershell
python src/webapp.py                 # then open http://127.0.0.1:8000
python src/webapp.py --no-camera     # website only, no models needed
```

It adds a login, the baby's profile, live video with warnings, a 7-day sleep log, and sleep and hunger estimates. Monitoring starts once a parent logs in. Unlike `main.py`, the web app only raises alarms while a baby is detected, so an empty bed stays quiet. [WEBAPP.md](WEBAPP.md) has all options, how each feature works, and the known limits.

The site uses plain HTTP, so keep it on your home network.

## Status and results

- [x] Face + baby detector, including infrared-style and dark images (v5)
- [x] First pillow detector
- [x] Alarm logic, live monitor and parent web app
- [ ] Real posture model with 4 classes: `back`, `stomach`, `side`, `face_covered`
- [ ] Better pillow detector
- [ ] Other bed objects: `loose_blanket`, `stuffed_toy`, `bumper`
- [ ] Test on real night-vision footage

| Model | Validation images | Result |
|---|---|---|
| Face + baby v5, colour + grayscale | 40 (20 photos, each in colour and grayscale) | mAP50 0.80, recall 0.72 |
| Face + baby v5, simulated dark infrared | 20 | mAP50 0.64, recall 0.69 (v3: 0.22 and 0.25) |
| Pillow | 50 | mAP50 0.49, recall 0.44 |
| Posture (3-class) | 74 | accuracy 0.80 |

What these numbers mean:

- **The validation sets are small**, so treat the results as rough. The infrared images are converted colour photos, not real night-vision footage.
- **The pillow detector misses more than half of the pillows** in its validation set.
- **The posture model is a stand-in** to test the pipeline. With the planned 4-class model, `stomach` and `face_covered` will raise ALARM and `side` will raise WARNING.

## Training your own models

### Data

No images are in this repository: they are large, have their own licenses, and may show real infants. Each dataset is a Roboflow export in **YOLOv8** format, unzipped into `data/raw/`. Ask Gavin for access to the Roboflow workspace.

| Folder | Labels in the export |
|---|---|
| `data/raw/roboflow_face/` | `baby`, `open eye`, `close eye`, `nose` |
| `data/raw/roboflow_pillow/` | `pillow` and other objects |
| `data/raw/roboflow_posture/` | `dangerous`, `safe`, `warning` |

Class definitions for labeling are in [data/LABELING_GUIDE.md](data/LABELING_GUIDE.md).

**Privacy and safety:** never put a real infant in a dangerous position or near pillows or loose blankets for a photo; use a doll. Only use footage of real infants with the parents' consent, and never commit it.

### Face + baby detector

The face box is computed from the eye and nose labels.

```powershell
python src/make_face_dataset.py --keep-negatives --keep-baby
python src/train_objects.py --data data/face/face.yaml --name face_baby_det_v3
python src/train_face_baby_v4_ir.py --out .        # adds grayscale copies
python src/train_face_baby_v5_hardir.py --out .    # adds dark, blurry, noisy copies
```

Run the steps in this order. v4 and v5 are saved in `runs/detect/face_baby_det_v4/` and `..._v5/`, but the scripts and `main.py` look for earlier weights in `runs/detect/model/<name>/weights/best.pt`. So copy each finished `best.pt` there before the next step. If you don't, v5 trains fine but its final comparison stops with a missing-file error.

### Pillow detector

```powershell
python src/make_pillow_dataset_v2.py
python src/train_objects.py --data data/pillow/pillow.yaml --name pillow
```

`train_objects_map50.py` takes the same options but picks `best.pt` by mAP50.

### Posture classifier

```powershell
python src/make_posture_dataset.py
python src/train_posture.py --data data/test_postures
```

Each training run prints where it saved the weights. If that isn't one of the default paths above, copy the file there or pass its path with `--face-model`, `--pillow-model` or `--posture-model`.

## Project structure

```
safesleep/
├── src/
│   ├── main.py                        # live monitor
│   ├── alarm_logic.py                 # OK / WARNING / ALARM rules + self-test
│   ├── webapp.py                      # web server and API
│   ├── monitor_service.py             # camera + models for the web app
│   ├── sleep_routine.py, hunger.py    # sleep and hunger estimates + self-tests
│   ├── web_store.py                   # SQLite database (accounts, sleeps, feeds)
│   ├── web/                           # HTML, CSS and JavaScript pages
│   ├── make_face_dataset.py           # Roboflow export -> face + baby training set
│   ├── make_face_val_ir.py            # grayscale copy of the face validation set
│   ├── make_pillow_dataset_v1.py      # older: pillow / not_pillow classification folders
│   ├── make_pillow_dataset_v2.py      # Roboflow export -> pillow detection set
│   ├── make_posture_dataset.py        # Roboflow export -> posture crops
│   ├── train_objects.py, train_objects_map50.py
│   ├── train_face_baby_v4_ir.py, train_face_baby_v5_hardir.py
│   ├── train_posture.py
│   ├── check_env.py, smoke_test.py    # check CUDA / the webcam
│   └── pipeline.py, utils.py          # empty placeholders
├── data/LABELING_GUIDE.md             # class definitions
├── WEBAPP.md                          # web app guide
├── config.yaml                        # empty placeholder
└── requirements.txt                   # package list from Gavin's PC (see Setup)
```

Not in git: `data/` (except the labeling guide), `runs/`, `models/`, `webdata/`, all weights, images and videos.

## Troubleshooting

- **`CUDA available: False` on a GPU machine:** update the NVIDIA driver (`nvidia-smi` should work), then run `pip uninstall -y torch torchvision` and repeat step 2 of the setup.
- **`WinError 193` when importing torch:** Python is probably 32-bit. `python -c "import struct; print(struct.calcsize('P')*8)"` should print `64`.
- **Training hangs on Windows:** set `workers=0` in the training script.
- **`Cannot open source: 0`:** another app is using the camera, or it has a different number. Try `--source 1`.

## Credits and licenses

- Posture data: [Infant-Safe-Sleep-Detection](https://universe.roboflow.com/bhone-min-thant/infant-safe-sleep-detection-f2dvm) by `bhone-min-thant` on Roboflow Universe, CC BY 4.0.
- Face and pillow data: Roboflow projects, CC BY 4.0 according to their exports.
- Models are built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Check its terms before distributing this project.
