import cv2
from ultralytics import YOLO

model = YOLO("models/yolo26n.pt")
results = model.predict("samples/bus.jpg", conf=0.25)
result = results[0]

for box in result.boxes:
    name = result.names[int(box.cls[0])]
    score = float(box.conf[0])
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    print(name, round(score, 2), x1, y1, x2, y2)

annotated = result.plot()
cv2.imwrite("outputs/bus_result.jpg", annotated)
print("Saved")