import urllib.request
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw
from transformers import pipeline

st.set_page_config(
    page_title="AI Dự đoán Tuổi & Giới tính",
    page_icon="🔍",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #e2e8f0;
        color: #0f172a;
    }
    .main-title {
        text-align: center;
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 0.25rem;
        color: #0f172a;
    }
    .sub-title {
        text-align: center;
        color: #334155;
        margin-bottom: 1.5rem;
    }
    .gradio-card {
        background-color: #ffffff;
        border: 1.5px solid #94a3b8;
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
        margin-bottom: 12px;
    }
    .gradio-card h2, .gradio-card h3, .gradio-card label, .gradio-card p {
        color: #0f172a !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #f8fafc !important;
        border: 1.5px dashed #475569 !important;
        color: #0f172a !important;
    }
    div.stButton > button {
        width: 100%;
        background-color: #c2410c;
        color: #ffffff !important;
        font-weight: 700;
        border-radius: 8px;
        border: 1px solid #9a3412;
        padding: 0.65rem 1rem;
    }
    div.stButton > button:hover {
        background-color: #9a3412;
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

device = 0 if torch.cuda.is_available() else -1


@st.cache_resource
def load_models():
    haar = None
    try:
        xml_path = Path("/tmp/haarcascade_frontalface_default.xml")
        if not xml_path.exists() or xml_path.stat().st_size < 10000:
            url = (
                "https://raw.githubusercontent.com/opencv/opencv/4.x/data/"
                "haarcascades/haarcascade_frontalface_default.xml"
            )
            urllib.request.urlretrieve(url, str(xml_path))

        candidate = cv2.CascadeClassifier(str(xml_path))
        if hasattr(candidate, "empty") and not candidate.empty():
            haar = candidate
    except Exception:
        haar = None

    age_clf = pipeline(
        "image-classification",
        model="nateraw/vit-age-classifier",
        device=device,
    )
    gender_clf = pipeline(
        "image-classification",
        model="rizvandwiki/gender-classification",
        device=device,
    )
    return haar, age_clf, gender_clf


def detect_faces(image_pil, haar):
    boxes = []
    if haar is None:
        return boxes
    try:
        gray = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2GRAY)
        faces = haar.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40),
        )
        for x, y, w, h in faces:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
    except Exception:
        pass
    return boxes


st.markdown(
    '<div class="main-title">AI Dự đoán Tuổi & Giới tính từ Khuôn mặt</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Sử dụng mô hình <b>nateraw/vit-age-classifier</b> &amp; '
    '<b>rizvandwiki/gender-classification</b></div>',
    unsafe_allow_html=True,
)

haar, age_clf, gender_clf = load_models()

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown('<div class="gradio-card">', unsafe_allow_html=True)
    st.subheader("Ảnh đầu vào")
    mode = st.radio(
        "Chọn nguồn ảnh",
        ["Tải ảnh lên", "Webcam"],
        horizontal=True,
    )

    if mode == "Tải ảnh lên":
        uploaded = st.file_uploader(
            "Chọn ảnh khuôn mặt (JPG, PNG)",
            type=["jpg", "jpeg", "png"],
        )
        img = Image.open(uploaded).convert("RGB") if uploaded else None
    else:
        cam = st.camera_input("Chụp ảnh từ webcam")
        img = Image.open(cam).convert("RGB") if cam else None

    if img is not None:
        st.image(img, caption="Ảnh gốc", use_container_width=True)

    analyze_btn = st.button("Phân tích khuôn mặt")
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown('<div class="gradio-card">', unsafe_allow_html=True)
    st.subheader("Kết quả phân tích")

    if img is None:
        st.info("Chưa có dữ liệu. Hãy tải ảnh lên hoặc chụp từ webcam ở cột bên trái.")
    elif analyze_btn or img is not None:
        with st.spinner("Đang phân tích khuôn mặt..."):
            boxes = detect_faces(img, haar)
            annotated = img.copy()
            draw = ImageDraw.Draw(annotated)
            w_img, h_img = img.size

            if boxes:
                results = []
                for i, (x1, y1, x2, y2) in enumerate(boxes, start=1):
                    px, py = int((x2 - x1) * 0.15), int((y2 - y1) * 0.15)
                    crop = img.crop(
                        (
                            max(0, x1 - px),
                            max(0, y1 - py),
                            min(w_img, x2 + px),
                            min(h_img, y2 + py),
                        )
                    )
                    g_top = gender_clf(crop)[0]
                    a_top = age_clf(crop)[0]
                    g_label = "Nữ" if "female" in g_top["label"].lower() else "Nam"
                    color = "#FF4081" if g_label == "Nữ" else "#00C853"

                    draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                    results.append(
                        f"**Khuôn mặt #{i}:** {g_label} (`{g_top['score']*100:.2f}%`) — "
                        f"Nhóm tuổi **`{a_top['label']}`** (`{a_top['score']*100:.2f}%`)"
                    )
                st.image(annotated, caption="Ảnh đã nhận diện", use_container_width=True)
                for line in results:
                    st.success(line)
            else:
                g_top = gender_clf(img)[0]
                a_top = age_clf(img)[0]
                g_label = "Nữ" if "female" in g_top["label"].lower() else "Nam"
                st.image(img, caption="Ảnh phân tích (toàn khung)", use_container_width=True)
                st.warning(
                    "Không khoanh vùng được khuôn mặt riêng lẻ, đang phân tích trên toàn bộ ảnh."
                )
                st.success(
                    f"**Kết quả:** {g_label} (`{g_top['score']*100:.2f}%`) — "
                    f"Nhóm tuổi **`{a_top['label']}`** (`{a_top['score']*100:.2f}%`)"
                )
    st.markdown("</div>", unsafe_allow_html=True)
