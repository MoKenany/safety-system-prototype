from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt

# 1️⃣ تحميل الموديل
model = YOLO("C:\\Users\\Mohamed amr\\Documents\\nti course\\full project Deployment\\Integration\\Integration\\test\\yolov8_defect_model_best.pt")

# 2️⃣ مسار الصورة
image_path = "C:\\Users\\Mohamed amr\\Documents\\nti course\\full project Deployment\\Integration\\Integration\\test\\test.jpeg"

# 3️⃣ تشغيل الموديل
results = model.predict(
    source=image_path,
    imgsz=640,
    conf=0.25
)

# 4️⃣ رسم الـ detections
result_image = results[0].plot()

# 5️⃣ عرض الصورة
plt.figure(figsize=(12, 8))
plt.imshow(result_image)
plt.axis("off")
plt.show()