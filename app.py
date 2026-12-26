import cv2
import numpy as np
import streamlit as st
import torch
from facenet_pytorch import MTCNN
from PIL import Image, ImageDraw
from transformers import pipeline

st.set_page_config(page_title="AI Dự đoán Tuổi & Giới tính", layout="wide")

device = 0 if torch.cuda.is_available() else -1
torch_device = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def load_models():
    haar = None
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        candidate = cv2.CascadeClassifier(cascade_path)
        if candidate is not None and not candidate.empty():
            haar = candidate
    except Exception:
        haar = None

    mtcnn = MTCNN(keep_all=True, device=torch_device)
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
    return haar, mtcnn, age_clf, gender_clf


def detect_faces(image_pil, detector_type, haar, mtcnn):
    boxes = []
    if detector_type == "Nhanh (Haar Cascade)" and haar is not None:
        gray = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2GRAY)
        faces = haar.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        for x, y, w, h in faces:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
    else:
        raw_boxes, _ = mtcnn.detect(image_pil)
        if raw_boxes is not None:
            w_img, h_img = image_pil.size
            for box in raw_boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_img, x2), min(h_img, y2)
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
    return boxes


st.title("AI Dự đoán Tuổi & Giới tính từ Khuôn mặt")

haar, mtcnn, age_clf, gender_clf = load_models()

col1, col2 = st.columns(2)
with col1:
    detector = st.radio(
        "Bộ phát hiện khuôn mặt",
        ["Chính xác hơn (MTCNN)", "Nhanh (Haar Cascade)"],
    )
    mode = st.radio("Nguồn ảnh", ["Tải ảnh lên", "Webcam"])
    if mode == "Tải ảnh lên":
        uploaded = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png"])
        img = Image.open(uploaded).convert("RGB") if uploaded else None
    else:
        cam = st.camera_input("Chụp từ webcam")
        img = Image.open(cam).convert("RGB") if cam else None

with col2:
    if img is None:
        st.info("Chưa có dữ liệu. Hãy tải ảnh hoặc chụp từ webcam.")
    else:
        boxes = detect_faces(img, detector, haar, mtcnn)
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        w_img, h_img = img.size

        if not boxes:
            st.warning("Không tìm thấy khuôn mặt nào. Thử đổi sang MTCNN.")
        else:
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
                st.markdown(
                    f"**Khuôn mặt #{i}:** {g_label} ({g_top['score']*100:.2f}%) — "
                    f"Nhóm tuổi `{a_top['label']}` ({a_top['score']*100:.2f}%)"
                )
        st.image(annotated, use_container_width=True)
