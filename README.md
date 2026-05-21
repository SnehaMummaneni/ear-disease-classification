# Ear Disease Classification using YOLOv11n-cls

Automated ear disease classification from otoscope images
using CLAHE preprocessing and YOLOv11n-cls deep learning model.

## Classes
- Acute Otitis Media
- Cerumen Impaction
- Chronic Otitis Media
- Myringosclerosis
- Normal

## Results
| Metric | Value |
|--------|-------|
| CV Accuracy | 99.80% ± 0.27% |
| CV F1 Score | 99.80% ± 0.27% |
| AUC-ROC | 1.000 |
| Model Size | 3.2 MB |
| Inference | 0.5ms/image |

## Pipeline
Raw image → Gamma correction → CLAHE → Green boost → Sharpen → YOLOv11n-cls

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```python
from preprocessing.pipeline import full_preprocess
from ultralytics import YOLO

model = YOLO('models/best_model.pt')
# Download model from releases tab
```

## Dataset
Dataset not included due to size.
Structure your dataset as:
data/
├── train/class_name/images
├── val/class_name/images
└── test/class_name/images

## Hardware (Coming Soon)
Edge deployment on Raspberry Pi 5 with automated PTA integration.