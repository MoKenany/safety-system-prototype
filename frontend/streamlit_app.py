
import io

import pandas as pd
import requests
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="PPE / Defect / Fall Detection",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main { background-color: #0e1117; }
        .block-container { padding-top: 2rem; }
        .model-card {
            border-radius: 14px;
            padding: 1rem 1.2rem;
            background: linear-gradient(145deg, #161b22, #1c222b);
            border: 1px solid #2a2f3a;
            margin-bottom: 0.8rem;
        }
        .metric-pill {
            display: inline-block;
            padding: 4px 14px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .pill-green { background: #143d1c; color: #52d868; }
        .pill-orange { background: #402c10; color: #ffab40; }
        .pill-red { background: #3d1414; color: #ff5c5c; }
        h1, h2, h3 { font-family: 'Segoe UI', sans-serif; }
    </style>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.title("⚙️ الإعدادات")
    backend_url = st.text_input("Backend URL", value="http://localhost:8000")
    st.markdown("---")
    st.subheader("اختار الموديلز")
    run_ppe = st.checkbox("🦺 PPE Detection", value=True)
    run_defect = st.checkbox("🔍 Defect Detection", value=True)
    run_fall = st.checkbox("🧍 Fall Detection", value=True)
    st.markdown("---")
    st.caption("كل موديل بياخد نسخة مستقلة من الصورة ويشتغل عليها لوحده.")

st.title("🛡️ نظام كشف الـ PPE / العيوب / السقوط")
st.caption("ارفع صورة واحدة وهيتشغل عليها كل موديل بشكل منفصل، وتشوف نتيجة كل موديل جنب بعض.")

uploaded_file = st.file_uploader("ارفع صورة", type=["jpg", "jpeg", "png", "bmp"])


def call_model_endpoint(endpoint: str, file_bytes: bytes, filename: str):
    files = {"file": (filename, file_bytes, "image/jpeg")}
    response = requests.post(f"{backend_url}{endpoint}", files=files, timeout=120)
    response.raise_for_status()
    return response.json()


def render_result(column, title: str, icon: str, result: dict, extra_flag: str = None):
    with column:
        st.markdown(f"### {icon} {title}")
        if "error" in result:
            st.error(result["error"])
            return

        import base64
        image_bytes = base64.b64decode(result["annotated_image_base64"])
        st.image(Image.open(io.BytesIO(image_bytes)), use_container_width=True)

        count = result.get("count", 0)
        pill_class = "pill-green" if count == 0 else "pill-orange"
        st.markdown(
            f'<span class="metric-pill {pill_class}">عدد الاكتشافات: {count}</span>',
            unsafe_allow_html=True,
        )

        if extra_flag and result.get(extra_flag):
            st.markdown(
                '<span class="metric-pill pill-red">⚠️ تم رصد حالة سقوط</span>',
                unsafe_allow_html=True,
            )

        detections = result.get("detections", [])
        if detections:
            df = pd.DataFrame(detections)[["class_name", "confidence"]]
            df.columns = ["النوع", "نسبة الثقة"]
            df["نسبة الثقة"] = (df["نسبة الثقة"] * 100).round(1).astype(str) + "%"
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("مفيش اكتشافات في الصورة دي.")


if uploaded_file is not None:
    col_preview, _ = st.columns([1, 2])
    with col_preview:
        st.image(uploaded_file, caption="الصورة الأصلية", use_container_width=True)

    if st.button("🚀 شغّل الموديلز", type="primary"):
        file_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name

        active_models = []
        if run_ppe:
            active_models.append(("ppe", "/predict/ppe", "PPE Detection", "🦺", None))
        if run_defect:
            active_models.append(("defect", "/predict/defect", "Defect Detection", "🔍", None))
        if run_fall:
            active_models.append(("fall", "/predict/fall", "Fall Detection", "🧍", "fall_detected"))

        if not active_models:
            st.warning("اختار موديل واحد على الأقل من القائمة الجانبية.")
        else:
            columns = st.columns(len(active_models))
            for column, (key, endpoint, title, icon, flag) in zip(columns, active_models):
                with st.spinner(f"جاري تشغيل {title}..."):
                    try:
                        result = call_model_endpoint(endpoint, file_bytes, filename)
                    except requests.exceptions.RequestException as error:
                        result = {"error": f"تعذر الاتصال بالـ backend: {error}"}
                render_result(column, title, icon, result, extra_flag=flag)
else:
    st.info("⬆️ ارفع صورة عشان تبدأ.")
