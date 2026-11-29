# PCB Defect Detection Using YOLOv8

An AI-powered PCB defect detection system that uses YOLOv8 object detection models to identify and locate defects in printed circuit boards. The project compares three model configurations and provides an interactive web application built with Streamlit.

## Project Overview

Printed Circuit Boards (PCBs) can contain manufacturing defects that affect their quality and functionality. Manual inspection can be time-consuming, so this project explores automated defect detection using deep learning.

The system detects seven types of PCB defects and displays their locations, predicted classes, and confidence scores.

## Defect Classes

The model detects the following seven defect categories:

1. Missing Hole
2. Mouse Bite
3. Open Circuit
4. Short
5. Spur
6. Spurious Copper
7. Pin Hole

## Dataset

**Dataset:** PCB Bare Board Defect Detection

**Source:** [Hugging Face — ParsaVictor/pcb-bare-board-defect-detection](https://huggingface.co/datasets/ParsaVictor/pcb-bare-board-defect-detection)

| Dataset Split | Images |
|---|---:|
| Training | 18,276 |
| Validation | 1,090 |
| Testing | 1,017 |

The dataset contains PCB images with object-detection annotations. The complete dataset is not included in this repository.

## Models and Experiments

Three YOLOv8 configurations were trained and evaluated:

| Model | Image Size | Epochs |
|---|---:|---:|
| YOLOv8n | 640 × 640 | 5 |
| YOLOv8s | 640 × 640 | 5 |
| YOLOv8n | 416 × 416 | 5 |

These experiments compare model size and input image resolution to examine their effect on detection accuracy and inference speed.

## Test Results

The following results were obtained on the held-out test dataset.

| Metric | YOLOv8n 640 | YOLOv8s 640 | YOLOv8n 416 |
|---|---:|---:|---:|
| Precision | 86.92% | **88.14%** | 85.61% |
| Recall | **83.04%** | 82.65% | 76.10% |
| mAP@50 | 87.27% | **88.28%** | 82.06% |
| mAP@50-95 | **55.37%** | 55.14% | 49.72% |
| Inference Time | 4.4 ms | 8.7 ms | **2.4 ms** |
| Parameters | 3.01M | 11.13M | 3.01M |

### Model Selection

YOLOv8s at 640 × 640 was selected as the primary model because it achieved the highest test precision and mAP@50.

YOLOv8n at 640 × 640 is a useful lightweight alternative. It achieved the highest recall and mAP@50-95 among the three configurations, with lower inference time than YOLOv8s.

YOLOv8n at 416 × 416 offered the fastest inference but had lower detection accuracy.

*Note: These experiments were trained for five epochs and are intended as a comparative project study, not a claim of fully optimized production performance.*

## Application Features

The Streamlit application provides:

- Upload PCB images in JPG, JPEG, or PNG format.
- Select a confidence threshold.
- Detect PCB defects using the trained YOLOv8s model.
- View the original and annotated images.
- Display detected defect classes and confidence scores.
- View a summary of detected defects.
- Download the annotated output image.

## Project Structure

```text
PCB-Defect-Detection/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   └── app.py
│
├── data/
│   └── README.md
│
├── deployment/
│
├── models/
│   ├── YOLOv8n_640/
│   │   ├── best.pt
│   │   ├── results.csv
│   │   └── results.png
│   │
│   ├── YOLOv8s_640/
│   │   ├── best.pt
│   │   ├── results.csv
│   │   └── results.png
│   │
│   └── YOLOv8n_416/
│       ├── best.pt
│       ├── results.csv
│       └── results.png
│
├── notebooks/
│   └── PCB_Defect_Detection.ipynb
│
├── reports/
│   ├── REPORT.md
│   ├── results/
│   └── figures/
│
├── scripts/
│
├── tests/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/hamzatahir142/PCB-Defect-Detection.git
cd PCB-Defect-Detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
streamlit run app/app.py
```

Open the local URL displayed in your terminal to use the application.

**Important:** The application requires the selected model weights at:

```text
models/YOLOv8s_640/best.pt
```

Make sure `app/app.py` loads the model from this location.

## Technologies Used

- Python
- YOLOv8
- Ultralytics
- PyTorch
- OpenCV
- Streamlit
- Google Colab

## Limitations and Future Improvements

- Train for more epochs to explore further accuracy improvements.
- Experiment with additional YOLO architectures.
- Improve detection of challenging defect categories.
- Evaluate performance on a wider range of PCB images.
- Explore deployment optimizations for faster inference.

## Author

Developed as a Machine Learning course project.

**GitHub Repository:** https://github.com/hamzatahir142/PCB-Defect-Detection
