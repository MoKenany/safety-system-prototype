import logging
import os
from collections import deque
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
from ultralytics import YOLO


# Backend-configurable inputs and constants
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n-pose.pt")
INPUT_VIDEO_PATH = os.path.join(BASE_DIR, "fall.mp4")
OUTPUT_VIDEO_PATH = os.path.join(BASE_DIR, "output_warning_video.mp4")
INPUT_IMAGE_PATH = os.path.join(BASE_DIR, "fall.jpeg")
IMAGE_OUTPUT_PATH = os.path.join(BASE_DIR, "fall_result.jpg")

DEVICE = "cpu"
BUFFER_SIZE = 5
FALL_SCORE_THRESHOLD = 60
LYING_SCORE_THRESHOLD = 35
IMAGE_FALL_SCORE_THRESHOLD = 35

WEIGHT_DROP_SPEED_HIGH = 40
WEIGHT_DROP_SPEED_LOW = 20
WEIGHT_TORSO_NONE = 25
WEIGHT_TORSO_LOW = 10
WEIGHT_ASPECT_RATIO_HIGH = 20
WEIGHT_ASPECT_RATIO_LOW = 10
WEIGHT_TORSO_TILT = 15

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

ImageInput = Union[str, os.PathLike, np.ndarray]


def load_model(model_path: str = MODEL_PATH) -> YOLO:
    """Load the pose model so backend code can replace the model path easily."""
    try:
        logging.info("Loading YOLO model from: %s", model_path)
        return YOLO(model_path)
    except Exception as error:
        logging.error("Failed to load YOLO model: %s", error)
        raise RuntimeError(f"YOLO Model Initialization Error: {error}") from error


def _score_posture(
    keypoints: np.ndarray,
    box: np.ndarray,
    frame_height: int,
    drop_speed: float = 0.0,
) -> Dict[str, Any]:
    """Calculate posture metrics shared by image and video analysis."""
    left_shoulder, right_shoulder = keypoints[5], keypoints[6]
    left_hip, right_hip = keypoints[11], keypoints[12]

    shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2.0
    hip_y = (left_hip[1] + right_hip[1]) / 2.0
    torso_height = hip_y - shoulder_y

    x1, y1, x2, y2 = map(int, box)
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    aspect_ratio = box_width / box_height
    normalized_drop_speed = (drop_speed / frame_height) * 100

    score = 0
    if normalized_drop_speed > 3.5:
        score += WEIGHT_DROP_SPEED_HIGH
    elif normalized_drop_speed > 2.0:
        score += WEIGHT_DROP_SPEED_LOW

    if torso_height < 20.0:
        score += WEIGHT_TORSO_NONE
    elif torso_height < 35.0:
        score += WEIGHT_TORSO_LOW

    if aspect_ratio > 1.25:
        score += WEIGHT_ASPECT_RATIO_HIGH
    elif aspect_ratio > 0.95:
        score += WEIGHT_ASPECT_RATIO_LOW

    shoulder_x = (left_shoulder[0] + right_shoulder[0]) / 2.0
    hip_x = (left_hip[0] + right_hip[0]) / 2.0
    if abs(shoulder_x - hip_x) > torso_height:
        score += WEIGHT_TORSO_TILT

    posture = "Falling" if score >= FALL_SCORE_THRESHOLD else (
        "Lying" if score >= LYING_SCORE_THRESHOLD or (torso_height < 20.0 and aspect_ratio > 1.1)
        else "Standing"
    )
    return {
        "posture": posture,
        "fall_score": score,
        "torso_height": torso_height,
        "aspect_ratio": aspect_ratio,
        "box": [x1, y1, x2, y2],
    }


def _image_score_posture(keypoints: np.ndarray, box: np.ndarray) -> Dict[str, Any]:
    """Classify one image using static pose geometry; images have no drop history."""
    left_shoulder, right_shoulder = keypoints[5], keypoints[6]
    left_hip, right_hip = keypoints[11], keypoints[12]
    torso_height = ((left_hip[1] + right_hip[1]) - (left_shoulder[1] + right_shoulder[1])) / 2.0
    x1, y1, x2, y2 = map(int, box)
    aspect_ratio = max(1, x2 - x1) / max(1, y2 - y1)
    shoulder_x = (left_shoulder[0] + right_shoulder[0]) / 2.0
    hip_x = (left_hip[0] + right_hip[0]) / 2.0

    score = 0
    if torso_height < 20.0:
        score += WEIGHT_TORSO_NONE
    elif torso_height < 35.0:
        score += WEIGHT_TORSO_LOW
    if aspect_ratio > 1.25:
        score += WEIGHT_ASPECT_RATIO_HIGH
    elif aspect_ratio > 0.95:
        score += WEIGHT_ASPECT_RATIO_LOW
    if abs(shoulder_x - hip_x) > max(torso_height, 1.0):
        score += WEIGHT_TORSO_TILT

    posture = "Falling" if score >= IMAGE_FALL_SCORE_THRESHOLD else (
        "Lying" if score >= LYING_SCORE_THRESHOLD or (torso_height < 20.0 and aspect_ratio > 1.1)
        else "Standing"
    )
    return {"posture": posture, "fall_score": score, "box": [x1, y1, x2, y2]}


def detect_fall_in_image(
    image: ImageInput,
    output_path: Optional[str] = IMAGE_OUTPUT_PATH,
    model: Optional[YOLO] = None,
) -> Dict[str, Any]:
    """Detect a fall in one image and optionally save the annotated image."""
    frame = cv2.imread(os.fspath(image)) if isinstance(image, (str, os.PathLike)) else image.copy()
    if frame is None:
        raise ValueError("Unable to read the input image")

    detector = model or load_model()
    results = detector.predict(frame, device=DEVICE, verbose=False)
    people: List[Dict[str, Any]] = []
    annotated = frame.copy()

    for result in results:
        annotated = result.plot(labels=False, boxes=False)
        if result.keypoints is None or result.boxes is None:
            continue
        keypoints_data = result.keypoints.xy.cpu().numpy()
        boxes_data = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else np.ones(len(boxes_data))
        for keypoints, box, confidence in zip(keypoints_data, boxes_data, confidences):
            if len(keypoints) < 13 or not np.all(keypoints[[5, 6, 11, 12], 0] > 0):
                continue
            posture = _image_score_posture(keypoints, box)
            posture["confidence"] = float(confidence)
            people.append(posture)
            color = (0, 0, 255) if posture["posture"] == "Falling" else ((0, 165, 255) if posture["posture"] == "Lying" else (0, 255, 0))
            x1, y1, x2, y2 = posture["box"]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label_text = f"Image {posture['posture']} ({posture['fall_score']}pts)"
            (text_width, text_height), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            text_y1 = max(y1 - 25, 10)
            cv2.rectangle(
                annotated,
                (x1, text_y1),
                (x1 + text_width, text_y1 + text_height + 10),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label_text,
                (x1, text_y1 + text_height + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    if output_path is not None:
        output_directory = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(output_directory, exist_ok=True)
        if not cv2.imwrite(output_path, annotated):
            raise IOError(f"Unable to save annotated image: {output_path}")

    return {
        "fall_detected": any(person["posture"] == "Falling" for person in people),
        "people": people,
        "annotated_image": annotated,
        "output_path": output_path,
    }


def process_video(
    input_path: Union[str, int] = INPUT_VIDEO_PATH,
    output_path: str = OUTPUT_VIDEO_PATH,
    model: Optional[YOLO] = None,
) -> Dict[str, Any]:
    """Process a video with the existing temporal logic and save only the full output video."""
    if not os.path.exists(input_path) and not isinstance(input_path, int):
        raise FileNotFoundError(f"Input video file not found: {input_path}")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width == 0 or height == 0:
        cap.release()
        raise ValueError("Invalid video dimensions")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise IOError(f"Unable to create output video: {output_path}")
    detector = model or load_model()
    histories: Dict[int, deque] = {}
    fall_count = 0

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            any_person_falling = False
            current_ids = set()
            results = detector.track(frame, persist=True, device=DEVICE, verbose=False)
            for result in results:
                frame = result.plot(labels=False, boxes=False)
                if result.keypoints is None or result.boxes is None or result.boxes.id is None:
                    continue
                keypoints_data = result.keypoints.xy.cpu().numpy()
                boxes_data = result.boxes.xyxy.cpu().numpy()
                track_ids = result.boxes.id.int().cpu().tolist()
                current_ids.update(track_ids)
                for index, track_id in enumerate(track_ids):
                    keypoints = keypoints_data[index]
                    if len(keypoints) < 13 or not np.all(keypoints[[5, 6, 11, 12], 0] > 0):
                        continue
                    history = histories.setdefault(track_id, deque(maxlen=5))
                    hip_y = (keypoints[11][1] + keypoints[12][1]) / 2.0
                    history.append(hip_y)
                    drop_speed = history[-1] - history[0] if len(history) >= 2 else 0.0
                    posture = _score_posture(keypoints, boxes_data[index], height, drop_speed)
                    if posture["posture"] == "Falling":
                        any_person_falling = True
                    x1, y1, x2, y2 = posture["box"]
                    color = (0, 0, 255) if posture["posture"] == "Falling" else ((0, 165, 255) if posture["posture"] == "Lying" else (0, 255, 0))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"ID:{track_id} {posture['posture']} ({posture['fall_score']}pts)", (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

            for track_id in list(histories):
                if track_id not in current_ids:
                    del histories[track_id]
            if any_person_falling:
                fall_count += 1
            writer.write(frame)
    finally:
        cap.release()
        writer.release()

    return {"success": True, "output_path": output_path, "fall_frames": fall_count}


if __name__ == "__main__":
    result = detect_fall_in_image("fall.jpeg", IMAGE_OUTPUT_PATH)
    #result = process_video("fall.mp4", OUTPUT_VIDEO_PATH)