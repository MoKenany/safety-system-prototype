# Integration — PPE / Defect / Fall Detection

مشروع الـ Integration بتاع الـ Person 5: backend يشغّل التلات موديلز، وفرونت إند Streamlit
بسيط ومرن يعرض النتايج جنب بعض. **مفيش قاعدة بيانات في المشروع** خالص، زي ما اتطلب.

## هيكل المشروع

```
Integration/
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app - endpoints للموديلات
│   │   ├── config.py                  # مسارات الـ weights + أسماء الكلاسات + thresholds
│   │   ├── models/
│   │   │   ├── onnx_yolo.py           # wrapper عام لأي موديل ONNX (PPE + Defect)
│   │   │   └── fall_model.py          # adapter بيشغّل fall_detection_service.py الأصلي
│   │   ├── services/
│   │   │   └── fall_detection_service.py   # ملفك الأصلي زي ما هو، من غير أي تعديل في المنطق
│   │   └── utils/
│   │       └── image_utils.py         # عمل نسخة (copy) للصورة لكل موديل + base64
│   ├── weights/
│   │   ├── PPE_YOLO11s_model_best.onnx
│   │   ├── defect_model_best.onnx
│   │   └── yolov8n-pose.pt
│   └── requirements.txt
└── frontend/
    ├── streamlit_app.py                # الواجهة
    └── requirements.txt
```

## ليه كل موديل شغال بطريقة مختلفة؟

- **PPE** و **Defect**: موديلين `.onnx` — استخدمنا `onnxruntime` مباشرة (سريع وخفيف, من غير
  ما نحتاج نصدّر أو نعتمد على مكتبة ultralytics وقت الـ inference).
- **Fall Detection**: هو الوحيد اللي معاه ملف بايثون خاص بيه (`fall_detection_service.py`)
  فيه منطق مختلف (pose keypoints + posture scoring). إحنا **مانعناش الملف ده ولا غيرنا في
  منطقه** — بس عملنا `fall_model.py` كـ adapter بيستورد الملف الأصلي ويشغّل
  `detect_fall_in_image()` منه زي ما هي، وبس وجّهنا `MODEL_PATH` بتاعه لمكان الـ weights في
  المشروع الجديد.

## عمل نسخة (copy) لكل موديل

في `main.py`، كل صورة توصل بتتحول لـ `numpy array` مرة واحدة، وبعدين بناخد
`image.copy()` مستقل لكل موديل قبل ما نبعتها له — عشان لو أي موديل رسم (annotate) على
نسختـه، النسخ التانية تفضل نضيفة زي ما هي.

## طريقة التشغيل

### 1) الـ backend

```bash
cd backend
python -m venv venv && source venv/bin/activate      # (اختياري لكن مستحسن)
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

الـ endpoints:
- `POST /predict/ppe`     — صورة -> نتيجة موديل الـ PPE بس
- `POST /predict/defect`  — صورة -> نتيجة موديل الـ Defect بس
- `POST /predict/fall`    — صورة -> نتيجة موديل الـ Fall Detection بس
- `POST /predict/all`     — صورة -> نتيجة التلات موديلز مع بعض
- `GET  /health`          — تأكيد إن السيرفر شغال

توثيق تلقائي (Swagger) على: `http://localhost:8000/docs`

### 2) الـ frontend

```bash
cd frontend
pip install -r requirements.txt
streamlit run streamlit_app.py
```

هيفتح على `http://localhost:8501` — من الـ sidebar تقدر تغيّر عنوان الـ backend وتحدد
أنهي موديلات تشتغل.

## حاجات لازم تعدّلها بنفسك

- **أسماء كلاسات موديل الـ Defect** في `backend/app/config.py` (`DEFECT_CLASS_NAMES`) —
  حاليًا حطيت أسماء placeholder (`defect_0`, `defect_1`, ...) لإني معنديش أسماء الكلاسات
  الحقيقية اللي اتدرب عليها الموديل. استبدلها بالأسماء من `data.yaml` بتاعك.
- تأكد إن ترتيب `PPE_CLASS_NAMES` في نفس ملف الـ config مطابق لترتيب الكلاسات في تدريب
  موديل الـ PPE بتاع Person 1 (حطيت الترتيب المتوقع بناءً على الـ 10 classes اللي ذكرتها).
- الـ `CONF_THRESHOLD` و `IOU_THRESHOLD` لكل موديل قابلين للتعديل في نفس الملف لو حسيت إن
  فيه false positives كتير أو العكس.

## English summary

`backend/` is a FastAPI service exposing one endpoint per model (`/predict/ppe`,
`/predict/defect`, `/predict/fall`) plus a combined `/predict/all`. Each incoming image is
copied independently per model before inference, so annotations from one model never leak
into another's result. The PPE and Defect models (ONNX) run through a shared
`OnnxYoloDetector` wrapper using `onnxruntime`. The Fall Detection model is the only one with
its own Python file — it is kept unmodified in `services/fall_detection_service.py`, and a
thin adapter (`models/fall_model.py`) just points its `MODEL_PATH` at the new weights
location and calls `detect_fall_in_image()` as-is. `frontend/` is a Streamlit app that lets
the user upload one image, choose which models to run, and view each model's annotated
result and detections table side by side. No database is included, per your request.
