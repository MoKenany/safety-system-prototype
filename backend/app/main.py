import os
import logging
import subprocess
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from app import config
from app.models.fall_model import process_video as process_fall_video
from app.models.fall_model import predict as predict_fall_model
from app.models.ultralytics_models import UltralyticsDetector
from app.utils.image_utils import bytes_to_image, image_to_base64


logger = logging.getLogger("final-backend")
app = FastAPI(title="Final PPE, Defect, Segmentation and Fall API", version="1.0.0")

_ppe_detector = None
_defect_detector = None
_segmentation_detector = None

config.TEMP_DIR.mkdir(parents=True, exist_ok=True)


def _require_model(path: Path) -> None:
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"Model file is missing: {path.name}")


def get_ppe_detector() -> UltralyticsDetector:
    global _ppe_detector
    if _ppe_detector is None:
        _require_model(config.PPE_MODEL_PATH)
        _ppe_detector = UltralyticsDetector(str(config.PPE_MODEL_PATH), config.PPE_CONF_THRESHOLD, config.INPUT_SIZE, config.MODEL_COLORS["ppe"])
    return _ppe_detector


def get_defect_detector() -> UltralyticsDetector:
    global _defect_detector
    if _defect_detector is None:
        _require_model(config.DEFECT_MODEL_PATH)
        _defect_detector = UltralyticsDetector(str(config.DEFECT_MODEL_PATH), config.DEFECT_CONF_THRESHOLD, 224, config.MODEL_COLORS["defect"])
    return _defect_detector


def get_segmentation_detector() -> UltralyticsDetector:
    global _segmentation_detector
    if _segmentation_detector is None:
        _require_model(config.SEGMENTATION_MODEL_PATH)
        _segmentation_detector = UltralyticsDetector(str(config.SEGMENTATION_MODEL_PATH), config.SEGMENTATION_CONF_THRESHOLD, config.INPUT_SIZE, config.MODEL_COLORS["segmentation"])
    return _segmentation_detector


async def read_image(file: UploadFile):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="An image file is required")
    try:
        return bytes_to_image(await file.read())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


async def save_video_upload(file: UploadFile) -> Path:
    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="A video file is required")
    suffix = Path(file.filename or "input.mp4").suffix.lower() or ".mp4"
    input_path = config.TEMP_DIR / f"fall_input_{uuid.uuid4().hex}{suffix}"
    input_path.write_bytes(await file.read())
    return input_path


async def save_video(file: UploadFile) -> Path:
    return await save_video_upload(file)


def cleanup_files(*paths: Path) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def convert_to_browser_video(source_path: Path, target_path: Path) -> None:
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise RuntimeError("Video playback requires imageio-ffmpeg. Install backend requirements first.") from error

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(source_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(target_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Unable to encode browser-compatible video: {completed.stderr[-500:]}")


def run_detector(detector: UltralyticsDetector, image, segmentation: bool = False):
    result = detector.predict(image.copy(), segmentation=segmentation)
    result["annotated_image_base64"] = image_to_base64(result.pop("annotated_image"))
    return result


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/ppe")
async def ppe(file: UploadFile = File(...)):
    return {"model": "ppe", **run_detector(get_ppe_detector(), await read_image(file))}


@app.post("/predict/defect")
async def defect(file: UploadFile = File(...)):
    return {"model": "defect", **run_detector(get_defect_detector(), await read_image(file))}


@app.post("/predict/segmentation")
async def segmentation(file: UploadFile = File(...)):
    return {"model": "segmentation", **run_detector(get_segmentation_detector(), await read_image(file), segmentation=True)}


@app.post("/predict/fall")
async def fall(file: UploadFile = File(...)):
    try:
        result = predict_fall_model(await read_image(file))
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Fall image inference failed")
        raise HTTPException(status_code=500, detail=f"Fall image inference failed: {error}") from error
    return {"model": "fall", "detections": result["detections"], "count": len(result["detections"]), "fall_detected": result["fall_detected"], "annotated_image_base64": image_to_base64(result["annotated_image"])}


@app.post("/predict/fall/video")
async def fall_video(file: UploadFile = File(...)):
    input_path = await save_video_upload(file)
    raw_output_path = config.TEMP_DIR / f"fall_raw_{uuid.uuid4().hex}.mp4"
    output_path = config.TEMP_DIR / f"fall_output_{uuid.uuid4().hex}.mp4"
    try:
        result = process_fall_video(input_path, raw_output_path)
        convert_to_browser_video(raw_output_path, output_path)
    except (FileNotFoundError, IOError, ValueError, RuntimeError) as error:
        cleanup_files(input_path, raw_output_path, output_path)
        raise HTTPException(status_code=500, detail=str(error)) from error

    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename="fall_detection_result.mp4",
        headers={
            "X-Fall-Detected": str(result["fall_frames"] > 0).lower(),
            "X-Fall-Frames": str(result["fall_frames"]),
        },
        background=BackgroundTask(cleanup_files, input_path, raw_output_path, output_path),
    )


async def run_model_video(file: UploadFile, detector: UltralyticsDetector, segmentation: bool = False):
    input_path = await save_video(file)
    raw_output_path = config.TEMP_DIR / f"model_raw_{uuid.uuid4().hex}.mp4"
    output_path = config.TEMP_DIR / f"model_output_{uuid.uuid4().hex}.mp4"
    try:
        detector.process_video(str(input_path), str(raw_output_path), segmentation=segmentation)
        convert_to_browser_video(raw_output_path, output_path)
    except (FileNotFoundError, IOError, ValueError, RuntimeError) as error:
        cleanup_files(input_path, raw_output_path, output_path)
        raise HTTPException(status_code=500, detail=str(error)) from error

    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename="analysis_result.mp4",
        background=BackgroundTask(cleanup_files, input_path, raw_output_path, output_path),
    )


@app.post("/predict/ppe/video")
async def ppe_video(file: UploadFile = File(...)):
    return await run_model_video(file, get_ppe_detector())


@app.post("/predict/defect/video")
async def defect_video(file: UploadFile = File(...)):
    return await run_model_video(file, get_defect_detector())


@app.post("/predict/segmentation/video")
async def segmentation_video(file: UploadFile = File(...)):
    return await run_model_video(file, get_segmentation_detector(), segmentation=True)
