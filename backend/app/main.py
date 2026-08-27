
import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app import config
from app.models.fall_model import predict as fall_predict
from app.models.onnx_yolo import OnnxYoloDetector
from app.utils.image_utils import (
    bytes_to_image,
    image_to_base64,
    make_model_copy,
    new_request_id,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("integration-backend")

app = FastAPI(
    title="PPE / Defect / Fall Detection - Integration API",
    description="Backend بيوصل صورة واحدة بثلاث موديلز مستقلة، كل موديل ياخد نسخته الخاصة.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_ppe_detector = None
_defect_detector = None


def get_ppe_detector() -> OnnxYoloDetector:
    global _ppe_detector
    if _ppe_detector is None:
        logger.info("Loading PPE ONNX model...")
        _ppe_detector = OnnxYoloDetector(
            model_path=config.PPE_MODEL_PATH,
            class_names=config.PPE_CLASS_NAMES,
            input_size=config.PPE_INPUT_SIZE,
            conf_threshold=config.PPE_CONF_THRESHOLD,
            iou_threshold=config.PPE_IOU_THRESHOLD,
            box_color=config.MODEL_COLORS["ppe"],
        )
    return _ppe_detector


def get_defect_detector() -> OnnxYoloDetector:
    global _defect_detector
    if _defect_detector is None:
        logger.info("Loading Defect ONNX model...")
        _defect_detector = OnnxYoloDetector(
            model_path=config.DEFECT_MODEL_PATH,
            class_names=config.DEFECT_CLASS_NAMES,
            input_size=config.DEFECT_INPUT_SIZE,
            conf_threshold=config.DEFECT_CONF_THRESHOLD,
            iou_threshold=config.DEFECT_IOU_THRESHOLD,
            box_color=config.MODEL_COLORS["defect"],
        )
    return _defect_detector


@app.get("/health")
def health_check():
    return {"status": "ok"}


async def _read_upload(file: UploadFile):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="الملف المرفوع لازم يكون صورة")
    raw_bytes = await file.read()
    try:
        return bytes_to_image(raw_bytes)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


def _run_onnx_model(detector: OnnxYoloDetector, image_copy):
    detections = detector.predict(image_copy)
    annotated = detector.draw(image_copy, detections)
    return {
        "detections": detections,
        "annotated_image_base64": image_to_base64(annotated),
        "count": len(detections),
    }


@app.post("/predict/ppe")
async def predict_ppe(file: UploadFile = File(...)):
    original = await _read_upload(file)
    image_copy = make_model_copy(original)  
    result = _run_onnx_model(get_ppe_detector(), image_copy)
    result["model"] = "ppe"
    return result


@app.post("/predict/defect")
async def predict_defect(file: UploadFile = File(...)):
    original = await _read_upload(file)
    image_copy = make_model_copy(original)  
    result = _run_onnx_model(get_defect_detector(), image_copy)
    result["model"] = "defect"
    return result


@app.post("/predict/fall")
async def predict_fall(file: UploadFile = File(...)):
    original = await _read_upload(file)
    image_copy = make_model_copy(original)  
    fall_result = fall_predict(image_copy)
    return {
        "model": "fall",
        "detections": fall_result["detections"],
        "annotated_image_base64": image_to_base64(fall_result["annotated_image"]),
        "count": len(fall_result["detections"]),
        "fall_detected": fall_result["fall_detected"],
    }


@app.post("/predict/all")
async def predict_all(file: UploadFile = File(...)):
    original = await _read_upload(file)
    request_id = new_request_id()

    ppe_copy = make_model_copy(original)
    defect_copy = make_model_copy(original)
    fall_copy = make_model_copy(original)

    ppe_result = _run_onnx_model(get_ppe_detector(), ppe_copy)
    defect_result = _run_onnx_model(get_defect_detector(), defect_copy)
    fall_raw = fall_predict(fall_copy)
    fall_result = {
        "detections": fall_raw["detections"],
        "annotated_image_base64": image_to_base64(fall_raw["annotated_image"]),
        "count": len(fall_raw["detections"]),
        "fall_detected": fall_raw["fall_detected"],
    }

    return {
        "request_id": request_id,
        "ppe": ppe_result,
        "defect": defect_result,
        "fall": fall_result,
    }
