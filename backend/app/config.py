
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
TEMP_DIR = os.path.join(BASE_DIR, "temp_uploads")
os.makedirs(TEMP_DIR, exist_ok=True)


PPE_MODEL_PATH = os.path.join(WEIGHTS_DIR, "PPE_YOLO11s_model_best.onnx")
PPE_INPUT_SIZE = 640
PPE_CONF_THRESHOLD = 0.35
PPE_IOU_THRESHOLD = 0.45
PPE_CLASS_NAMES = [
    "helmet", "no_helmet",
    "vest", "no_vest",
    "gloves", "no_gloves",
    "goggles", "no_goggles",
    "boots", "no_boots",
]


DEFECT_MODEL_PATH = os.path.join(WEIGHTS_DIR, "defect_model_best.onnx")
DEFECT_INPUT_SIZE = 640
DEFECT_CONF_THRESHOLD = 0.35
DEFECT_IOU_THRESHOLD = 0.45
DEFECT_CLASS_NAMES = [
    "defect_0", "defect_1", "defect_2", "defect_3", "defect_4",
]


FALL_MODEL_PATH = os.path.join(WEIGHTS_DIR, "yolov8n-pose.pt")

MODEL_COLORS = {
    "ppe": (0, 200, 0),
    "defect": (255, 140, 0),
    "fall": (0, 0, 255),
}
