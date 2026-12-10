import cv2
from ultralytics import YOLO

capture = cv2.VideoCapture("traffic.mp4")
ok, frame = capture.read()
capture.release()

print(ok)

if ok:
    print(frame.shape)
    model = YOLO("yolo11n.pt")
    
    vehicle_names = {"car"}
    vehicle_ids = [
        class_id
        for class_id, name in model.names.items()
        if name in vehicle_names
    ]
    
    image_size = 1280
    result = model.predict(frame, imgsz=image_size, conf=0.25, classes=vehicle_ids, verbose=False)[0]
    print("탐지한 박스 수:", len(result.boxes))

    if len(result.boxes) > 0:
        box = result.boxes[0]
        class_id = int(box.cls.item())

        print("물체 이름", model.names[class_id])
        print("신뢰도 점수", box.conf.item())
        print("박스 좌표", box.xyxy[0].tolist())

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        first_car = frame[y1:y2, x1:x2]
        cv2.imwrite("first_car.jpg", first_car)

    for box in result.boxes:
        class_id = int(box.cls.item())
        name = model.names[class_id]

        if name in vehicle_names:
            print(f"{name}  {box.conf.item():.3f}")

    annotated = result.plot()
    
    cv2.imwrite(f"yolo_{image_size}.jpg", annotated)
