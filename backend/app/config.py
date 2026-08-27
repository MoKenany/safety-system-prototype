from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = BASE_DIR / "weights"
TEMP_DIR = BASE_DIR / "temp_uploads"

PPE_MODEL_PATH = WEIGHTS_DIR / "ppe.onnx"
DEFECT_MODEL_PATH = WEIGHTS_DIR / "defect.pt"
SEGMENTATION_MODEL_PATH = WEIGHTS_DIR / "rust_segmentation.pt"
FALL_MODEL_PATH = WEIGHTS_DIR / "fall_pose.pt"

PPE_CONF_THRESHOLD = 0.35
DEFECT_CONF_THRESHOLD = 0.40
SEGMENTATION_CONF_THRESHOLD = 0.25
INPUT_SIZE = 640

MODEL_COLORS = {
    "ppe": (0, 200, 0),
    "defect": (255, 140, 0),
    "segmentation": (0, 165, 255),
}
