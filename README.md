# COC Farming Bot

Automated Clash of Clans farming bot driven by a custom-trained YOLOv8 object detector, EasyOCR loot scanning, and ADB device control. Designed for headless operation on any Android device or emulator, with a Tkinter control panel for interactive use.

---

## How it works

```
ADB screenshot → OCR loot check → skip / YOLO air-defense scan → deploy troops → wait → read stats → repeat
```

Each cycle:
1. **Matchmaking** – taps through attack/matchmake/enter UI via OpenCV template matching
2. **Loot filter** – EasyOCR reads gold + elixir from the enemy base preview; skips if below threshold
3. **Air defense detection** – custom YOLOv8n model locates all air defenses in the screenshot
4. **Troop deployment** – places earthquake spells on each detected AD, then shuffles and drops Electro Dragons, Grand Warden, Stone Slammer, Baby Dragons at randomized coordinates
5. **Battle exit** – waits ~60 s, reads destruction %, logs earned resources, returns home
6. **Anti-pattern behavior** – random delays with jitter, configurable chance to skip attacks, occasional idle actions (check chat, super troops, builder tab)

---

## Tech stack

| Layer | Library |
|---|---|
| Object detection | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) |
| OCR | [EasyOCR](https://github.com/JaidedAI/EasyOCR) |
| Computer vision | OpenCV |
| Deep learning | PyTorch (GPU/CPU auto-select) |
| Android control | adbutils |
| GUI | Tkinter (stdlib) |
| Config | YAML |

---

## Project structure

```
coc_detector/
├── bot_core.py          # BotRunner — the main farming loop
├── main.py              # CLI entrypoint
├── gui.py               # Tkinter control panel with live stats & log
├── air_defense_api.py   # YOLOv8 detection wrapper (single / batch)
├── train.py             # YOLO training pipeline
├── detect.py            # One-shot detection script (debugging)
├── validate.py          # Model validation
├── config.yaml          # All tunable parameters (thresholds, spawns, …)
├── config.py            # Config loader
├── stats.py             # Persistent stats (JSON)
├── bot_logging.py       # Logging setup
├── settings_gui.py      # In-app settings editor
└── templates/           # UI button templates for OpenCV matching
```

---

## Setup

### Prerequisites

- Python 3.10+
- CUDA-capable GPU recommended (CPU works, but OCR is slow)
- ADB installed and on PATH
- Android device or emulator running Clash of Clans at **1920×1080**

### Install

```bash
pip install -r coc_detector/requirements.txt
```

### Train the air defense detector

Collect labelled screenshots with [LabelImg](https://github.com/HumanSignal/labelImg) into `dataset/images/` and `dataset/labels/`, then:

```bash
cd coc_detector
python train.py
```

The best checkpoint is saved to `runs/train/air_defense_detector/weights/best.pt`.

### Configure

Edit `coc_detector/config.yaml`:

```yaml
thresholds:
  min_earning: 800000       # skip bases below this gold + elixir
  air_defense_conf: 0.3     # YOLO confidence threshold
  earthquake_count: 11      # max earthquake spells per attack

behavior:
  skip_attack_chance: 0.08  # fraction of matchmakes to back out of
  idle_check_chance: 0.2    # fraction of cycles with random idle action
```

Spawn coordinates (`spawns.*`) are pixel positions on a 1080p screen — adjust if your resolution differs.

### Run

**GUI (recommended):**
```bash
cd coc_detector
python gui.py
```

**CLI:**
```bash
cd coc_detector
python main.py
```

---

## Air defense detector API

The detector is also usable standalone:

```python
from PIL import Image
from air_defense_api import AirDefenseDetector

detector = AirDefenseDetector("runs/train/air_defense_detector/weights/best.pt")
image = Image.open("screenshot.png")

for det in detector.detect(image, conf_threshold=0.3):
    x1, y1, x2, y2 = det["bbox"]
    print(f"Air defense at ({x1},{y1})–({x2},{y2})  conf={det['confidence']:.1%}")
```

Batch processing and best-only helpers (`detect_batch`, `get_best_detection`, `count_air_defenses`) are also available.

---

## Stats

After each cycle the bot persists gold / elixir / dark elixir earned and destruction % to `stats.json`. The GUI displays running totals live.

---

## Requirements

```
ultralytics>=8.0.0
opencv-python>=4.8.0
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pillow>=10.0.0
pyyaml>=6.0
adbutils>=1.2.0
easyocr>=1.7.0
```
