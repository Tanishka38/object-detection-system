import time
import cv2
from ultralytics import YOLO
from counter import count_objects

model = YOLO("models/yolo26n.pt")
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise SystemExit("Camera not found")

while True:
    start = time.time()
    success, frame = camera.read()
    if not success:
        break

    result = model.predict(frame, conf=0.4, verbose=False)[0]
    annotated = result.plot()
    counts = count_objects(result)
    y = 70
    for name, total in counts.items():
        cv2.putText(annotated, f"{name}: {total}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        y += 30

    fps = 1 / (time.time() - start)
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Object Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()