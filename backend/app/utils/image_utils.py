"""
image_utils.py
--------------
مسؤول عن حاجتين:
1) لما توصل صورة للسيرفر، نعمل منها *نسخة منفصلة* لكل موديل (زي ما طلبت بالظبط)
   عشان كل موديل يشتغل على نسخته لوحده من غير ما يأثر على التاني (خصوصًا إن الفال ديتكشن
   بيرسم على الصورة annotate جوانية).
2) تحويل الصورة الملونة (numpy array) لـ base64 عشان الـ frontend يقدر يعرضها.
"""
import base64
import uuid

import cv2
import numpy as np


def bytes_to_image(image_bytes: bytes) -> np.ndarray:
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("الملف اللي اتبعت مش صورة صالحة")
    return image


def make_model_copy(image: np.ndarray) -> np.ndarray:
    """نسخة مستقلة تمامًا (deep copy) من الصورة عشان كل موديل ياخد نسخته الخاصة."""
    return image.copy()


def image_to_base64(image: np.ndarray) -> str:
    success, buffer = cv2.imencode(".jpg", image)
    if not success:
        raise ValueError("فشل تحويل الصورة الناتجة إلى JPEG")
    return base64.b64encode(buffer).decode("utf-8")


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]
