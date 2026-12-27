import tempfile
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO
from src.counter import count_objects

st.set_page_config(page_title="Object Detection", page_icon="🔍", layout="wide")


@st.cache_resource
def load_model():
    return YOLO("models/yolo26n.pt")


model = load_model()
st.title("🔍 Intelligent Object Detection System")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.40, 0.05)
image_tab, video_tab = st.tabs(["🖼️ Image", "🎬 Video"])

with image_tab:
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if file is not None:
        image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        result = model.predict(image, conf=conf, verbose=False)[0]
        annotated = result.plot()

        st.image(annotated, channels="BGR")
        st.subheader("Object count")
        st.write(dict(count_objects(result)))

        success, buffer = cv2.imencode(".jpg", annotated)
        st.download_button("Download result", buffer.tobytes(),
                           file_name="detection.jpg", mime="image/jpeg",
                           on_click="ignore")

        rows = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            rows.append({"object": result.names[int(box.cls[0])],
                         "confidence": round(float(box.conf[0]), 2),
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2})

        report = pd.DataFrame(rows)
        st.dataframe(report)
        st.download_button("Download CSV", report.to_csv(index=False),
                           file_name="detections.csv", mime="text/csv",
                           on_click="ignore")

with video_tab:
    video_file = st.file_uploader("Upload a short video", type=["mp4", "avi", "mov"])

    if video_file is not None and st.button("Process video"):
        with tempfile.TemporaryDirectory() as folder:
            input_path = Path(folder) / ("input" + Path(video_file.name).suffix)
            output_path = Path(folder) / "output.mp4"
            input_path.write_bytes(video_file.getvalue())

            video = cv2.VideoCapture(str(input_path))
            fps = video.get(cv2.CAP_PROP_FPS) or 25
            size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            writer = cv2.VideoWriter(str(output_path),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            peak = Counter()

            with st.spinner("Processing..."):
                while True:
                    success, frame = video.read()
                    if not success:
                        break
                    result = model.predict(frame, conf=conf, verbose=False)[0]
                    writer.write(result.plot())
                    peak |= count_objects(result)

            video.release()
            writer.release()

            st.subheader("Maximum objects seen in one frame")
            st.write(dict(peak))
            st.download_button("Download video", output_path.read_bytes(),
                               file_name="detection.mp4", mime="video/mp4",
                               on_click="ignore")