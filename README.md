# Qwen-Generated Fire Safety Equipment Dataset Pipeline

A automated dataset generation pipeline for AI-assisted fire safety inspection.

---

## Key Features

- **Two-image guided editing**
  - Image 1: black canvas + red bounding boxes
  - Image 2: randomly selected real equipment appearance
- **Automatic placement rules**
  - Random, non-overlapping boxes
  - Configurable scale, shape, and category rules
- **Real background synthesis**
  - Black canvas replaced by realistic room environment
- **YOLO-format label generation**
- **Config-driven batch generation**
  - Categories & count controlled by `.txt` files
  - Per-category control of prompts, box sizes, geometry

---

## Structure

DATASET_SCRIPT_NEW/
├── config/
│ ├── device_config.py # Per-category rules
│ └── global_config.yaml # Global settings
│
├── inputs/
│ ├── aspect_ratios/ # <category>.txt -> width/height ratio
│ └── equip_images/ # Reference images per category
│
├── lists/
│ ├── categories.txt # Enabled categories
│ └── counts.txt # Images to generate per category
│
├── outputs/
│ ├── images/ # Final images
│ ├── labels/ # YOLO bounding box labels
│ └── previews/ # Black canvas + bounding box previews
│
├── generate_dataset.py # Main pipeline entry
└── requirements.txt

---

## Configuration

### Global Settings

`config/global_config.yaml` controls:

| Module | Parameters |
|--------|------------|
| Canvas | resolution, background color, box width |
| Box sampling | overlap, IoU, margin |
| Qwen inference | model name, steps, seed, dtype |
| Output | image format, quality, save previews/labels |

### Per-Category Settings

`config/device_config.py` controls:

- prompt
- number of boxes per image
- scale range
- aspect ratio path
- reference image folder
- class id

---

## Installation

### Clone the repository
```bash
git clone https://github.com/AQUAFAN171029/Qwen-FireSafety-Dataset.git
cd dataset_script_new
```

### Create a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies
```bash
pip install -r requirements.txt
```
## Usage

### Edit category and/or count
```bash
vim lists/categories.txt
vim lists/counts.txt
```
### Run pipeline
```bash
python generate_dataset.py
```
Outputs will be saved under:
```bash
outputs/images/
outputs/labels/
outputs/previews/
```

Version 1.0
Edited on 25 Dec. 2025 by Tianyu FAN