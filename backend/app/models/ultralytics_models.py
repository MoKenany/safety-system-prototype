from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


class UltralyticsDetector:
    def __init__(self, path: str, confidence: float, image_size: int, color: tuple[int, int, int]):
        self.model = YOLO(path)
        self.confidence = confidence
        self.image_size = image_size
        self.color = color

    def predict(self, image: np.ndarray, segmentation: bool = False) -> dict[str, Any]:
        result = self.model.predict(
            source=image,
            imgsz=self.image_size,
            conf=self.confidence,
            retina_masks=segmentation,
            verbose=False,
        )[0]
        detections = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            for box, confidence, class_id in zip(boxes, confidences, class_ids):
                detections.append({
                    "class_id": int(class_id),
                    "class_name": result.names[int(class_id)],
                    "confidence": float(confidence),
                    "box": [float(value) for value in box],
                })

        annotated = result.plot().copy()
        response: dict[str, Any] = {
            "detections": detections,
            "annotated_image": annotated,
            "count": len(detections),
        }
        if segmentation and result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            union = masks.max(axis=0) > 0.5 if len(masks) else np.zeros((1, 1), dtype=bool)
            response["mask_count"] = int(len(masks))
            response["segmented_area_percent"] = float(union.mean() * 100)
        return response

    def process_video(self, input_path: str, output_path: str, segmentation: bool = False) -> dict[str, Any]:
        capture = cv2.VideoCapture(input_path)
        if not capture.isOpened():
            raise ValueError(f"Unable to open video: {input_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError("Invalid video dimensions")

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise IOError(f"Unable to create output video: {output_path}")

        processed_frames = 0
        detected_frames = 0
        total_detections = 0
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                result = self.predict(frame, segmentation=segmentation)
                writer.write(result["annotated_image"])
                processed_frames += 1
                total_detections += result["count"]
                if result["count"] > 0:
                    detected_frames += 1
        finally:
            capture.release()
            writer.release()

        return {
            "success": True,
            "output_path": output_path,
            "processed_frames": processed_frames,
            "detected_frames": detected_frames,
            "total_detections": total_detections,
        }
