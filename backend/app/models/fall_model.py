"""
fall_model.py
-------------
موديل الـ Fall Detection هو الوحيد اللي جاله ملف بايثون خاص بيه (fall_detection_service.py)
فيه منطق مختلف تمامًا عن باقي الموديلز (pose keypoints + scoring + history buffer للفيديو).
عشان كده إحنا مش بنعيد كتابة المنطق ده تاني ولا بنحوله لـ ONNX - إحنا بنشغّله *زي ما هو*
عن طريق استيراد الملف الأصلي (app/services/fall_detection_service.py) واستدعاء
detect_fall_in_image() منه مباشرة، وبس بنغيّر MODEL_PATH بتاعه يشاور على مكان الـ weights
في مشروع الـ Integration.

لو لسه محتاج تستخدم الفيديو (process_video) هو موجود جاهز جوه نفس الملف الأصلي.
"""
import numpy as np

from app import config
from app.services import fall_detection_service as fall_engine

# نوجّه الموديل لمكان الـ weights بتاعنا في backend/weights بدل المسار الافتراضي في الملف الأصلي
fall_engine.MODEL_PATH = config.FALL_MODEL_PATH

_model_instance = None


def _get_model():
    """Lazy singleton - الموديل يتحمل مرة واحدة بس أول ما حد يطلب fall detection."""
    global _model_instance
    if _model_instance is None:
        _model_instance = fall_engine.load_model(config.FALL_MODEL_PATH)
    return _model_instance


def predict(image: np.ndarray):
    """
    بتاخد صورة BGR (نفس اللي بيرجعها cv2.imread) وترجّع نفس شكل الرد بتاع باقي الموديلز:
    detections (posture لكل شخص) + annotated_image.
    بتستخدم detect_fall_in_image() من الملف الأصلي زي ما هي من غير أي تعديل في منطقها.
    """
    model = _get_model()
    result = fall_engine.detect_fall_in_image(image=image, output_path=None, model=model)

    detections = []
    for person in result["people"]:
        x1, y1, x2, y2 = person["box"]
        detections.append({
            "class_id": 0 if person["posture"] == "Standing" else (1 if person["posture"] == "Lying" else 2),
            "class_name": person["posture"],
            "confidence": round(person.get("confidence", 0.0), 4),
            "fall_score": person["fall_score"],
            "box": [float(x1), float(y1), float(x2), float(y2)],
        })

    return {
        "detections": detections,
        "annotated_image": result["annotated_image"],
        "fall_detected": result["fall_detected"],
    }


def process_video(input_path, output_path):
    """Run the original temporal fall-detection pipeline on a video file."""
    return fall_engine.process_video(
        input_path=input_path,
        output_path=output_path,
        model=_get_model(),
    )
