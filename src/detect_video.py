import cv2
from ultralytics import YOLO

model = YOLO("models/yolo26n.pt")
video = cv2.VideoCapture("samples/test.mp4")

if not video.isOpened():
    raise SystemExit("Video not found")

fps = video.get(cv2.CAP_PROP_FPS) or 25
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter("outputs/result.mp4",
                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

frames = 0
while True:
    success, frame = video.read()
    if not success:
        break
    result = model.predict(frame, conf=0.4, verbose=False)[0]
    writer.write(result.plot())
    frames += 1

video.release()
writer.release()
print("Frames processed:", frames)