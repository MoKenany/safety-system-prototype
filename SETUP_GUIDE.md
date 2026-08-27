# Factory Shield System Setup Guide

This guide explains how to install and run Factory Shield System on Windows from a clean machine.

## 1. Prerequisites

Install the following software:

- Git
- Python 3.13
- A modern web browser such as Chrome or Edge

The application runs on CPU by default. A GPU is not required for the provided runtime configuration.

### Install Git

Download Git for Windows from:

<https://git-scm.com/download/win>

During installation, the default options are sufficient. Open a new PowerShell window after installation and verify it:

```powershell
git --version
```

### Install Python

Download Python from:

<https://www.python.org/downloads/windows/>

During installation, enable **Add Python to PATH**. Open a new PowerShell window and verify:

```powershell
python --version
python -m pip --version
```

Python 3.13 is required because the shared requirements pin NumPy to a compatible wheel.

## 2. Get the Project

### Clone from Git

Replace the URL with the project repository URL:

```powershell
git clone <REPOSITORY_URL>
cd Factory-Shield-System
```

### Or open an existing copy

If the project is already on the computer, open PowerShell in the project root. The root must contain:

```text
backend/
frontend/
assets/
requirements.txt
README.md
```

Confirm the current directory:

```powershell
Get-Location
Get-ChildItem
```

## 3. Install Dependencies

This project uses one shared requirements file for both backend and frontend. Run this command from the project root:

```powershell
python -m pip install -r requirements.txt
```

The installation includes FastAPI, Uvicorn, Ultralytics, OpenCV, NumPy, imageio-ffmpeg, Streamlit, Requests, Pillow, and Pandas.

No separate FFmpeg installation is required. `imageio-ffmpeg` supplies the FFmpeg executable used to convert generated videos to browser-compatible H.264 MP4 files.

## 4. Verify the Model Files

Check that all four model files exist:

```powershell
Get-ChildItem .\backend\weights
```

Expected files:

```text
ppe.onnx
fall_pose.pt
defect.pt
rust_segmentation.pt
```

The application expects these exact names and locations. Do not rename them unless the paths are also updated in `backend/app/config.py`.

Before relying on Defect or Rust Segmentation predictions, confirm that those checkpoints are the trained project weights and not generic base-model weights.

## 5. Start the Backend

Open PowerShell in the project root and run:

```powershell
cd backend
python app.py
```

The launcher automatically stops processes listening on port `8000` before starting the backend. A successful startup displays:

```text
Starting Final Backend on http://127.0.0.1:8000
Application startup complete.
Uvicorn running on http://127.0.0.1:8000
```

Keep this terminal open.

### Check the Backend

Open a second PowerShell window and run:

```powershell
(Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health).Content
```

Expected response:

```json
{"status":"ok"}
```

You can also open the interactive API documentation:

<http://127.0.0.1:8000/docs>

## 6. Start the Frontend

Open a second terminal in the project root and run:

```powershell
python -m streamlit run frontend/streamlit_app.py
```

Streamlit normally opens the browser automatically. If it does not, open:

<http://localhost:8501>

The frontend is configured to use:

```text
http://127.0.0.1:8000
```

Keep the backend terminal running while using the frontend.

## 7. Use the Application

1. Choose `Image` or `Video` in the sidebar.
2. Select one or more features.
3. Upload a supported file.
4. Press **Run selected analysis**.
5. Review each model result in its own column.
6. For video input, play or download the annotated output for each selected model.

Supported image formats:

```text
JPG, JPEG, PNG, BMP
```

Supported video formats:

```text
MP4, AVI, MOV, MKV
```

## 8. Available Features

- **PPE Detection:** detects PPE-related objects and compliance classes.
- **Defect Detection:** detects industrial surface-defect regions.
- **Rust Segmentation:** returns rust masks and segmented-area information.
- **Fall Detection:** analyzes pose and posture for images; uses tracking, temporal history, and fall scoring for videos.

Every feature has an image endpoint and a video endpoint.

## 9. Troubleshooting

### Port 8000 is already in use

Use the project launcher instead of starting Uvicorn manually:

```powershell
cd backend
python app.py
```

It automatically cleans the process using port `8000`.

### `ModuleNotFoundError`

Install dependencies from the project root:

```powershell
python -m pip install -r requirements.txt
```

Make sure the same `python` command is used to install packages and run both applications.

### The frontend shows a 404

Check that the backend is the new project backend and that its API documentation includes:

```text
/predict/ppe/video
/predict/defect/video
/predict/segmentation/video
/predict/fall/video
```

### The frontend cannot connect

Confirm the backend health response:

```powershell
(Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health).Content
```

Also check the Backend URL field in the Streamlit sidebar.

### A model file is missing

Place the missing checkpoint in:

```text
backend/weights/
```

Use the exact names listed in the model-files section.

### A generated video does not play

Restart the backend after installing dependencies. The backend uses `imageio-ffmpeg` to encode output as H.264 MP4. The output can still be downloaded if the browser has playback limitations.

## 10. Stop the Application

In each running terminal, press:

```text
Ctrl+C
```

Stop the frontend and backend separately.

## 11. Git Workflow

Check the project status:

```powershell
git status
```

Create a branch for changes:

```powershell
git switch -c feature/your-change
```

Commit changes after reviewing them:

```powershell
git add README.md SETUP_GUIDE.md requirements.txt backend frontend assets
git commit -m "Document Factory Shield System setup"
```

Push the branch to the remote repository:

```powershell
git push -u origin feature/your-change
```

Large model files are ignored by `.gitignore`. Coordinate separately if the repository needs model storage through Git LFS or an artifact registry.
