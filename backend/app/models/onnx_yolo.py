"""
onnx_yolo.py
------------
Wrapper عام لأي موديل YOLO متصدّر بصيغة ONNX (زي موديل الـ PPE وموديل الـ defect).
مسؤول عن: تجهيز الصورة (letterbox + normalize) -> تشغيل الـ onnxruntime session ->
فك تشفير الخرج (decode) -> Non-Max Suppression -> رسم النتائج على الصورة.

استخدمنا كلاس واحد وكل موديل بياخد instance لوحده، عشان كل موديل يفضل مستقل تمامًا
عن التاني (weights مختلفة, classes مختلفة, thresholds مختلفة).
"""
from typing import List, Dict, Any, Tuple

import cv2
import numpy as np
import onnxruntime as ort


class OnnxYoloDetector:
    def __init__(
        self,
        model_path: str,
        class_names: List[str],
        input_size: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        box_color: Tuple[int, int, int] = (0, 255, 0),
    ):
        self.class_names = class_names
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.box_color = box_color

        # CPU execution provider - شغال في أي بيئة من غير ما نحتاج GPU
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    # -- Preprocessing --------------------------------------------------
    def _letterbox(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h, w = image.shape[:2]
        scale = self.input_size / max(h, w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        pad_x = (self.input_size - new_w) // 2
        pad_y = (self.input_size - new_h) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        return canvas, scale, (pad_x, pad_y)

    def _preprocess(self, image: np.ndarray):
        canvas, scale, pad = self._letterbox(image)
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0  # BGR -> RGB, normalize
        blob = blob.transpose(2, 0, 1)[None, :, :, :]  # HWC -> NCHW
        return np.ascontiguousarray(blob), scale, pad

    # -- Postprocessing ---------------------------------------------------
    def _postprocess(self, output: np.ndarray, scale: float, pad: Tuple[int, int], orig_shape: Tuple[int, int]):
        # خرج Ultralytics-exported ONNX بيكون shape = (1, 4+num_classes, num_boxes)
        predictions = np.squeeze(output).T  # -> (num_boxes, 4+num_classes)
        if predictions.ndim != 2 or predictions.shape[0] == 0:
            return []

        boxes_xywh = predictions[:, :4]
        class_scores = predictions[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        keep = confidences >= self.conf_threshold
        boxes_xywh, class_ids, confidences = boxes_xywh[keep], class_ids[keep], confidences[keep]
        if len(boxes_xywh) == 0:
            return []

        # xywh (center) -> xyxy, في مساحة الـ input (640x640)
        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = cx - bw / 2
        y1 = cy - bh / 2
        x2 = cx + bw / 2
        y2 = cy + bh / 2
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        # شيل الـ padding وارجع للـ scale الأصلي للصورة
        pad_x, pad_y = pad
        boxes_xyxy[:, [0, 2]] -= pad_x
        boxes_xyxy[:, [1, 3]] -= pad_y
        boxes_xyxy /= scale

        h, w = orig_shape
        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, w)
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, h)

        # NMS باستخدام OpenCV
        boxes_for_nms = [
            [x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes_xyxy
        ]
        indices = cv2.dnn.NMSBoxes(
            boxes_for_nms, confidences.tolist(), self.conf_threshold, self.iou_threshold
        )
        indices = np.array(indices).flatten() if len(indices) > 0 else []

        results = []
        for i in indices:
            x1, y1, x2, y2 = boxes_xyxy[i]
            class_id = int(class_ids[i])
            class_name = (
                self.class_names[class_id]
                if class_id < len(self.class_names)
                else f"class_{class_id}"
            )
            results.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": float(confidences[i]),
                "box": [float(x1), float(y1), float(x2), float(y2)],
            })
        return results

    # -- Public API -------------------------------------------------------
    def predict(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """image: BGR numpy array (زي اللي بيرجعها cv2.imread). بيرجع ليستة detections."""
        blob, scale, pad = self._preprocess(image)
        output = self.session.run(None, {self.input_name: blob})[0]
        return self._postprocess(output, scale, pad, image.shape[:2])

    def draw(self, image: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        annotated = image.copy()
        for det in detections:
            x1, y1, x2, y2 = map(int, det["box"])
            label = f"{det['class_name']} {det['confidence']:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), self.box_color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            top = max(y1 - th - 8, 0)
            cv2.rectangle(annotated, (x1, top), (x1 + tw + 4, top + th + 8), self.box_color, -1)
            cv2.putText(annotated, label, (x1 + 2, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        return annotated
