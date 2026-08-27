from __future__ import annotations

import base64
import io
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import streamlit as st
from PIL import Image


st.set_page_config(page_title="Vision Console", page_icon="V", layout="wide")

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
        :root { --ink: #182230; --muted: #667085; --line: #e4e7ec; --paper: #fff; --canvas: #f6f8fb; --teal: #087f8c; }
        .stApp { background: var(--canvas); color: var(--ink); }
        .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
        [data-testid="stSidebar"] { background: var(--paper); border-right: 1px solid var(--line); }
        [data-testid="stSidebar"] *, h1, h2, h3, p, label, button, [data-testid="stMetricValue"] { font-family: 'IBM Plex Sans Arabic', sans-serif; }
        h1, h2, h3 { color: var(--ink); letter-spacing: 0; }
        .eyebrow { color: var(--teal); font-size: .8rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
        .subtitle, .hint { color: var(--muted); }
        .status-bar { display: flex; gap: .55rem; align-items: center; border: 1px solid var(--line); background: var(--paper); padding: .7rem .9rem; margin: 1.2rem 0; }
        .status-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--teal); display: inline-block; }
        .status-label { color: var(--muted); font-size: .8rem; margin-bottom: .15rem; }
        .status-value { color: var(--ink); font-size: 1.75rem; line-height: 1.15; font-weight: 400; white-space: nowrap; }
        div[data-testid="stFileUploader"] { background: var(--paper); border: 1px dashed #b8c1cc; padding: .4rem; }
        .stButton > button[kind="primary"] { background: var(--teal); border-color: var(--teal); color: white; font-weight: 700; }
        [data-testid="stImage"] img { max-height: 460px; object-fit: contain; }
        [data-testid="stVideo"] video { max-width: 550px; max-height: 340px; object-fit: contain; }
    </style>
    """,
    unsafe_allow_html=True,
)


FEATURES = {
    "ppe": {"title": "PPE Detection", "endpoint": "/predict/ppe"},
    "defect": {"title": "Defect Detection", "endpoint": "/predict/defect"},
    "segmentation": {"title": "Rust Segmentation", "endpoint": "/predict/segmentation"},
    "fall": {"title": "Fall Detection", "endpoint": "/predict/fall"},
}

if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = {}
if "analysis_signature" not in st.session_state:
    st.session_state.analysis_signature = None


def image_from_base64(value: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(value)))


def fit_image(image: Image.Image, max_size: tuple[int, int] = (720, 460)) -> Image.Image:
    fitted = image.copy()
    fitted.thumbnail(max_size, Image.Resampling.LANCZOS)
    return fitted


def request_image(feature_key: str, backend_url: str, data: bytes, filename: str) -> dict:
    response = requests.post(
        f"{backend_url.rstrip('/')}{FEATURES[feature_key]['endpoint']}",
        files={"file": (filename, data, "image/jpeg")},
        timeout=180,
    )
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise requests.HTTPError(f"{response.status_code}: {detail}", response=response)
    return response.json()


def request_video(feature_key: str, backend_url: str, data: bytes, filename: str) -> dict:
    response = requests.post(
        f"{backend_url.rstrip('/')}{FEATURES[feature_key]['endpoint']}/video",
        files={"file": (filename, data, "video/mp4")},
        timeout=900,
    )
    response.raise_for_status()
    return {
        "video": response.content,
        "fall_detected": response.headers.get("X-Fall-Detected") == "true",
        "fall_frames": int(response.headers.get("X-Fall-Frames", "0")),
    }


def render_image_result(feature_key: str, result: dict) -> None:
    st.markdown(f"### {FEATURES[feature_key]['title']}")
    if "error" in result:
        st.error(result["error"])
        return
    st.image(fit_image(image_from_base64(result["annotated_image_base64"])), use_container_width=False)
    columns = st.columns(2)
    columns[0].metric("Detections", result.get("count", 0))
    if feature_key == "fall":
        with columns[1]:
            st.markdown('<div class="status-label">Fall status</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="status-value">{"Detected" if result.get("fall_detected") else "Clear"}</div>', unsafe_allow_html=True)
    elif feature_key == "segmentation":
        columns[1].metric("Segmented area", f"{result.get('segmented_area_percent', 0):.1f}%")
    else:
        columns[1].metric("Input", "Image")
    detections = result.get("detections", [])
    if detections:
        table = pd.DataFrame(detections)[["class_name", "confidence"]]
        table = table.rename(columns={"class_name": "Class", "confidence": "Confidence"})
        table["Confidence"] = (table["Confidence"] * 100).round(1).astype(str) + "%"
        st.dataframe(table, use_container_width=True, hide_index=True)
    else:
        st.info("No detections returned for this image.")


def render_video_result(feature_key: str, result: dict) -> None:
    st.markdown(f"### {FEATURES[feature_key]['title']}")
    if "error" in result:
        st.error(result["error"])
        return
    st.video(result["video"], format="video/mp4")
    if feature_key == "fall":
        st.markdown('<div class="status-label">Fall status</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="status-value">{"Detected" if result["fall_detected"] else "No fall detected"}</div>', unsafe_allow_html=True)
        st.caption(f"Frames flagged as falling: {result['fall_frames']}")
    st.download_button(
        "Download annotated video",
        data=result["video"],
        file_name=f"{feature_key}_analysis_result.mp4",
        mime="video/mp4",
        use_container_width=True,
        key=f"download_{feature_key}",
    )


with st.sidebar:
    st.markdown("## Vision Console")
    st.caption("Four-model inspection workspace")
    st.divider()
    backend_url = st.text_input("Backend URL", "http://127.0.0.1:8000")
    input_mode = st.radio("Input type", ["Image", "Video"], horizontal=True)
    st.markdown("### Select features")
    selected_features = [
        key for key, feature in FEATURES.items()
        if st.checkbox(feature["title"], value=True, key=f"selected_{key}")
    ]


st.markdown('<div class="eyebrow">Integrated visual inspection</div>', unsafe_allow_html=True)
st.title("Safety and Surface Intelligence")
st.markdown('<p class="subtitle">One workspace for PPE, defects, rust segmentation, and fall analysis.</p>', unsafe_allow_html=True)
st.markdown('<div class="status-bar"><span class="status-dot"></span><span class="hint">Choose an input type, select your models, then run the analysis.</span></div>', unsafe_allow_html=True)

if input_mode == "Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"], key="image_input")
else:
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"], key="video_input")

if uploaded:
    if input_mode == "Image":
        st.image(fit_image(Image.open(uploaded)), caption="Input image", use_container_width=False)
    else:
        st.video(uploaded)

    st.markdown(f'<p class="hint">{len(selected_features)} of {len(FEATURES)} features selected.</p>', unsafe_allow_html=True)
    input_signature = (input_mode, uploaded.name, len(uploaded.getvalue()), tuple(selected_features))
    if st.session_state.analysis_signature != input_signature:
        st.session_state.analysis_results = {}
        st.session_state.analysis_signature = input_signature

    if st.button("Run selected analysis", type="primary", use_container_width=True):
        if not selected_features:
            st.warning("Select at least one feature from the sidebar.")
        else:
            data = uploaded.getvalue()
            results = {}
            request_function = request_image if input_mode == "Image" else request_video
            with st.spinner("Processing selected models..."):
                with ThreadPoolExecutor(max_workers=len(selected_features)) as executor:
                    jobs = {
                        executor.submit(request_function, key, backend_url, data, uploaded.name): key
                        for key in selected_features
                    }
                    for job in as_completed(jobs):
                        key = jobs[job]
                        try:
                            results[key] = job.result()
                        except requests.RequestException as error:
                            results[key] = {"error": f"Backend request failed: {error}"}
                        except (KeyError, ValueError) as error:
                            results[key] = {"error": f"Invalid backend response: {error}"}

            st.session_state.analysis_results = results

    results = st.session_state.analysis_results
    if results:
        st.divider()
        st.markdown("## Analysis results")
        visible_features = [key for key in selected_features if key in results]
        result_columns = st.columns(len(visible_features), gap="large")
        for column, key in zip(result_columns, visible_features):
            with column:
                if input_mode == "Image":
                    render_image_result(key, results[key])
                else:
                    render_video_result(key, results[key])
else:
    st.info(f"Upload a {input_mode.lower()} to begin.")
