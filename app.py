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
    haar_status = "OK"
    try:
        candidates = [
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml",
            Path("/tmp/haarcascade_frontalface_default.xml"),
        ]
        xml_path = next(
            (p for p in candidates if p.exists() and p.stat().st_size > 10000),
            None,
        )

        if xml_path is None:
            xml_path = Path("/tmp/haarcascade_frontalface_default.xml")
            url = (
                "https://raw.githubusercontent.com/opencv/opencv/4.x/data/"
                "haarcascades/haarcascade_frontalface_default.xml"
            )
            urllib.request.urlretrieve(url, str(xml_path))

        candidate = cv2.CascadeClassifier(str(xml_path))
        if hasattr(candidate, "empty") and not candidate.empty():
            haar = candidate
        else:
            haar_status = f"Cascade rỗng hoặc không đọc được: {xml_path}"
    except Exception as e:
        haar_status = f"Lỗi tải Haar Cascade: {e}"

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
    return haar, haar_status, age_clf, gender_clf


def detect_faces(image_pil, haar):
    boxes = []
    if haar is None:
        return boxes

    rgb = np.array(image_pil)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    for src in (gray, gray_eq):
        faces = haar.detectMultiScale(
            src,
            scaleFactor=1.08,
            minNeighbors=3,
            minSize=(60, 60),
        )
        if len(faces) > 0:
            for x, y, w, h in faces:
                boxes.append((int(x), int(y), int(x + w), int(y + h)))
            break

    # Loại bỏ các khung trùng lặp gần nhau nếu có
    filtered = []
    for x1, y1, x2, y2 in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        keep = True
        for fx1, fy1, fx2, fy2 in filtered:
            ix1, iy1 = max(x1, fx1), max(y1, fy1)
            ix2, iy2 = min(x2, fx2), min(y2, fy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area = max(1, (x2 - x1) * (y2 - y1))
            if inter / area > 0.5:
                keep = False
                break
        if keep:
            filtered.append((x1, y1, x2, y2))

    return filtered


st.markdown(
    '<div class="main-title">AI Dự đoán Tuổi & Giới tính từ Khuôn mặt</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Sử dụng mô hình <b>nateraw/vit-age-classifier</b> &amp; '
    '<b>rizvandwiki/gender-classification</b></div>',
    unsafe_allow_html=True,
)

haar, haar_status, age_clf, gender_clf = load_models()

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
    else:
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
                    "Không khoanh vùng được khuôn mặt riêng lẻ, đang phân tích trên toàn bộ ảnh. "
                    f"({haar_status})"
                )
                st.success(
                    f"**Kết quả:** {g_label} (`{g_top['score']*100:.2f}%`) — "
                    f"Nhóm tuổi **`{a_top['label']}`** (`{a_top['score']*100:.2f}%`)"
                )
            st.markdown("</div>", unsafe_allow_html=True)
