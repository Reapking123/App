import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import pipeline
from facenet_pytorch import MTCNN
import gradio as gr

# Chọn thiết bị (ưu tiên GPU nếu Colab có bật T4 GPU)
device = 0 if torch.cuda.is_available() else -1
torch_device = "cuda" if torch.cuda.is_available() else "cpu"

print("Đang tải các mô hình AI từ Hugging Face...")

# 1. Bộ phát hiện khuôn mặt
try:
    haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
except AttributeError:
    # Khắc phục lỗi nếu cv2 bị mất thuộc tính CascadeClassifier do xung đột cài đặt
    import os
    print("Cảnh báo: Không thể tải trực tiếp cv2.CascadeClassifier. Thử tải lại cấu hình cv2...")
    # Buộc nạp lại thuộc tính cv2 bằng cách import trực tiếp hoặc định nghĩa rỗng
    haar_cascade = None

mtcnn = MTCNN(keep_all=True, device=torch_device)

# 2. Mô hình dự đoán Tuổi & Giới tính từ Hugging Face
age_classifier = pipeline(
    "image-classification",
    model="nateraw/vit-age-classifier",
    device=device
)
gender_classifier = pipeline(
    "image-classification",
    model="rizvandwiki/gender-classification",
    device=device
)

print("Đã tải xong toàn bộ mô hình!")

# Map nhãn tiếng Anh sang tiếng Việt
def translate_gender(label):
    if "female" in label.lower():
        return "Nữ"
    return "Nam"

def detect_faces(image_pil, detector_type):
    """Phát hiện khuôn mặt và trả về danh sách tọa độ (x1, y1, x2, y2)"""
    boxes = []
    if detector_type == "Nhanh (Haar Cascade)":
        if haar_cascade is None:
            # Trực quan hóa thông báo lỗi nếu CascadeClassifier bị lỗi
            raise RuntimeError("Bộ nhận diện Haar Cascade hiện không khả dụng. Vui lòng chuyển sang 'Chính xác hơn (MTCNN)'.")
        img_np = np.array(image_pil.convert("RGB"))
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        faces = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        for (x, y, w, h) in faces:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
    else:
        # Chính xác hơn (MTCNN)
        raw_boxes, _ = mtcnn.detect(image_pil.convert("RGB"))
        if raw_boxes is not None:
            w_img, h_img = image_pil.size
            for box in raw_boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_img, x2), min(h_img, y2)
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
    return boxes

def analyze_image(image, detector_type):
    if image is None:
        return None, "Chưa có dữ liệu. Hãy tải một bức ảnh khuôn mặt hoặc bật webcam để xem AI phân tích!"

    img_pil = image.convert("RGB")
    draw = ImageDraw.Draw(img_pil)
    w_img, h_img = img_pil.size

    # Bước 1: Phát hiện khuôn mặt
    try:
        boxes = detect_faces(img_pil, detector_type)
    except Exception as e:
        return img_pil, f"Đã xảy ra lỗi khi phát hiện khuôn mặt: {str(e)}. Hãy thử đổi sang chế độ khác!"

    if len(boxes) == 0:
        return img_pil, "Không tìm thấy khuôn mặt nào trong ảnh. Thử đổi sang chế độ 'Chính xác hơn (MTCNN)' hoặc chụp rõ mặt/đủ sáng hơn nhé!"

    results_md = f"### Phát hiện được **{len(boxes)}** khuôn mặt ({detector_type}):\n\n"

    for idx, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        # Cắt vùng khuôn mặt (thêm một chút viền để AI nhìn rõ bối cảnh tóc/mặt)
        pad_x = int((x2 - x1) * 0.15)
        pad_y = int((y2 - y1) * 0.15)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
        face_crop = img_pil.crop((cx1, cy1, cx2, cy2))

        # Bước 2: Dự đoán Giới tính (Classification)
        gender_preds = gender_classifier(face_crop)
        top_gender = gender_preds[0]
        gender_label = translate_gender(top_gender["label"])
        gender_conf = top_gender["score"] * 100

        # Bước 3: Dự đoán Tuổi (Nhóm tuổi từ model Hugging Face)
        age_preds = age_classifier(face_crop)
        top_age = age_preds[0]
        age_label = top_age["label"]
        age_conf = top_age["score"] * 100

        # Vẽ khung lên ảnh
        box_color = "#00C853" if gender_label == "Nam" else "#FF4081"
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=4)
        label_text = f"#{idx}: {gender_label} ({gender_conf:.1f}%) | {age_label} tuoi"
        # Vẽ nền chữ cho dễ đọc
        draw.rectangle([x1, max(0, y1 - 24), x1 + len(label_text) * 8 + 10, max(24, y1)], fill=box_color)
        draw.text((x1 + 5, max(4, y1 - 20)), label_text, fill="white")

        # Ghi báo cáo chi tiết
        results_md += (
            f"#### Khuôn mặt #{idx}\n"
            f"* **Giới tính (Classification):** `{gender_label}` — Độ tự tin: **{gender_conf:.2f}%**\n"
            f"* **Độ tuổi dự đoán:** `{age_label}` tuổi — Độ tự tin: **{age_conf:.2f}%**\n\n"
        )

    return img_pil, results_md

# Xây dựng giao diện Gradio giống bố cục trang web LSTS
with gr.Blocks(theme=gr.themes.Soft(), title="AI Dự đoán Tuổi & Giới tính (Hugging Face)") as demo:
    gr.Markdown(
        """
        # AI Dự đoán Tuổi & Giới tính từ Khuôn mặt
        *Chạy trên Google Colab với các mô hình từ **Hugging Face** (`nateraw/vit-age-classifier` & `rizvandwiki/gender-classification`).*
        - Hỗ trợ **Tải ảnh lên** hoặc **Chụp từ Webcam**.
        - Hỗ trợ **phát hiện nhiều khuôn mặt cùng lúc** và chuyển đổi 2 bộ nhận diện mặt.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            detector_choice = gr.Radio(
                choices=["Nhanh (Haar Cascade)", "Chính xác hơn (MTCNN)"],
                value="Chính xác hơn (MTCNN)",
                label="Chọn mô hình phát hiện khuôn mặt"
            )
            input_img = gr.Image(
                sources=["upload", "webcam"],
                type="pil",
                label="Đầu vào (Tải ảnh lên hoặc Mở Webcam)"
            )
            analyze_btn = gr.Button("Phân tích khuôn mặt", variant="primary")

        with gr.Column(scale=1):
            output_img = gr.Image(type="pil", label="Kết quả nhận diện trên ảnh")
            output_text = gr.Markdown("Chưa có dữ liệu. Hãy tải ảnh hoặc chụp webcam rồi bấm **Phân tích khuôn mặt**.")

    gr.Markdown(
        """
        ---
        ### Thử thách khám phá (Thử "đánh lừa" AI!)
        1. **Đo sai số:** Chụp ảnh chính diện, đủ sáng. AI đoán lệch bao nhiêu so với tuổi thật?
        2. **Thay đổi điều kiện ánh sáng & góc mặt:** Thử đeo kính, nghiêng đầu, che nửa mặt hoặc ngược sáng xem độ tự tin (%) thay đổi ra sao.
        3. **Ảnh ngoài phân phối (Out-of-distribution):** Tải thử ảnh nhân vật hoạt hình, anime hoặc tranh vẽ xem AI có nhận nhầm không.
        4. **So sánh 2 mô hình phát hiện mặt:** Đổi giữa `Haar Cascade` và `MTCNN` trên ảnh chụp nhóm hoặc góc nghiêng để xem sự khác biệt!
        """
    )

    analyze_btn.click(fn=analyze_image, inputs=[input_img, detector_choice], outputs=[output_img, output_text])
    # Tự động phân tích ngay khi đổi bộ detector hoặc tải ảnh mới
    detector_choice.change(fn=analyze_image, inputs=[input_img, detector_choice], outputs=[output_img, output_text])

demo.launch(share=True, debug=False)
