# Factory Shield System

Factory Shield System is an AI-powered visual safety and industrial inspection platform for manufacturing environments. It combines worker safety monitoring and surface-condition analysis in one FastAPI backend with a focused Streamlit interface.

The system accepts images and videos, runs the selected computer-vision models independently, and presents annotated results for fast operational review.

![Factory Shield System factory safety overview](assets/IMGs/factory_shield_overview.jpg)

_Overview image source: [Unsplash](https://unsplash.com/), downloaded for project documentation._

## Overview

Factory Shield is designed for two complementary factory workflows:

- **Worker safety:** identify personal protective equipment (PPE) compliance and detect potential falls.
- **Industrial inspection:** identify surface defects and segment rust or corrosion regions.

Each model has its own configuration, input path, confidence threshold, and inference flow. Image requests return structured detections and an annotated image. Video requests are processed frame by frame and return an annotated MP4 for playback and download.

## Core Features

### PPE Detection

Detects PPE-related classes such as helmets, vests, gloves, goggles, and boots, including missing-PPE classes when represented by the trained model.

![PPE detection example](assets/IMGs/PPE.jpeg)

### Defect Detection

Analyzes industrial surfaces and returns detected defect regions, class names, confidence values, and annotated images or videos.

![Defect detection example](assets/IMGs/defect_seg_detection.jpeg)

### Rust Segmentation

Identifies rust or corrosion regions and returns segmentation overlays, detected regions, and the percentage of the image covered by the predicted mask.

![Rust segmentation example](assets/IMGs/defect_seg_detection.jpeg)

### Fall Detection

Uses pose keypoints, posture scoring, tracking, and temporal history. It supports both static image analysis and video analysis. Video processing tracks people across frames and flags frames where the fall score reaches the configured threshold.

![Fall detection example](assets/IMGs/Fall.jpeg)

## Input and Output

### Image workflow

- Upload one JPG, JPEG, PNG, or BMP image.
- Select one or more features.
- Run the selected models independently.
- View the annotated image, detection count, classes, confidence values, fall status, or segmentation area.

### Video workflow

- Upload an MP4, AVI, MOV, or MKV video.
- Select one or more features.
- Each selected model processes the video frame by frame.
- The backend encodes the result as browser-compatible H.264 MP4.
- The frontend plays the result and provides a download button for every model.

## System Architecture

```text
                    +----------------------+
                    |  Streamlit Frontend  |
                    |  Image / Video UI    |
                    +----------+-----------+
                               |
                         HTTP multipart
                               |
                    +----------v-----------+
                    |     FastAPI API      |
                    | upload + routing     |
                    +----+----+----+-------+
                         |    |    |
              +----------+    |    +-----------+
              |               |                |
        +-----v-----+  +------v------+  +------v-------+
        | PPE Model |  | Defect     |  | Segmentation |
        | ONNX      |  | YOLO       |  | YOLO Seg     |
        +-----------+  +-------------+  +--------------+
                               |
                        +------v------+
                        | Fall Model  |
                        | Pose + Track|
                        +-------------+
```

## Project Structure

```text
Factory-Shield-System/
├── assets/
│   ├── IMGs/
│   │   ├── PPE.jpeg
│   │   ├── defect_seg_detection.jpeg
│   │   └── Fall.jpeg
│   └── Notebooks/
│       ├── final-ppe-detection.ipynb
│       ├── defect_detection.ipynb
│       └── Rust_Corrosion_Segmentation.ipynb
├── backend/
│   ├── app.py                         # Backend launcher and port cleanup
│   ├── app/
│   │   ├── main.py                    # FastAPI application and endpoints
│   │   ├── config.py                  # Model paths and thresholds
│   │   ├── models/
│   │   │   ├── fall_model.py          # Fall image/video adapter
│   │   │   └── ultralytics_models.py  # Detection and segmentation adapter
│   │   ├── services/
│   │   │   └── fall_detection_service.py
│   │   └── utils/
│   │       └── image_utils.py
│   ├── weights/
│   │   ├── ppe.onnx
│   │   ├── defect.pt
│   │   ├── rust_segmentation.pt
│   │   └── fall_pose.pt
│   └── temp_uploads/                   # Runtime temporary media
├── frontend/
│   └── streamlit_app.py               # Streamlit interface
├── requirements.txt                   # Shared dependencies
├── SETUP_GUIDE.md                     # Installation and execution guide
└── .gitignore
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Backend health check |
| `POST` | `/predict/ppe` | PPE image inference |
| `POST` | `/predict/defect` | Defect image inference |
| `POST` | `/predict/segmentation` | Rust segmentation image inference |
| `POST` | `/predict/fall` | Fall image inference |
| `POST` | `/predict/ppe/video` | PPE video inference |
| `POST` | `/predict/defect/video` | Defect video inference |
| `POST` | `/predict/segmentation/video` | Rust segmentation video inference |
| `POST` | `/predict/fall/video` | Fall tracking video inference |

Interactive API documentation is available at `http://127.0.0.1:8000/docs` while the backend is running.

## Model Artifacts

The runtime models are stored together in `backend/weights`. The notebooks in `assets/Notebooks` document the training workflows and preprocessing assumptions used for PPE, defect detection, and rust segmentation.

Before deployment, verify that `defect.pt` and `rust_segmentation.pt` are the trained project weights and that their embedded class names match the intended datasets. The runtime can load the files technically, but correct predictions depend on using the trained checkpoint files.

## Results

The platform produces:

- Bounding boxes and class labels for detection models.
- Confidence values for each detected object.
- Pose-based posture labels and fall status.
- Segmentation overlays and segmented-area percentage.
- Annotated images and browser-compatible annotated videos.
- Downloadable output videos for every selected video model.

## Technology Stack

- Python 3.13
- FastAPI and Uvicorn
- Ultralytics YOLO and YOLO Segmentation
- OpenCV
- NumPy
- imageio-ffmpeg for browser-compatible video encoding
- Streamlit
- Pandas, Requests, and Pillow

## Setup

See [SETUP_GUIDE.md](SETUP_GUIDE.md) for the complete installation and execution process, starting with Git and Python and ending with the running application.
