# Real-Time Intelligent Object Detection System

Object detection with a pretrained YOLO26n model, OpenCV and Streamlit.

## Demo
![App screenshot](screenshots/demo.png)

## Features
- Image upload with bounding boxes, labels, confidence scores and object counts
- Video upload with annotated video download
- Adjustable confidence threshold
- Annotated image and CSV downloads for images
- Real-time webcam detection with FPS and object counts (separate OpenCV script)

## Run Locally
```
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
Webcam: `python src/detect_webcam.py` (press q to quit)

## Limitations
- Detects only the 80 COCO classes
- Low light, small or hidden objects can be missed
- Video counts show the maximum per frame, not unique objects

## Credits
Uses Ultralytics YOLO (AGPL-3.0 license).