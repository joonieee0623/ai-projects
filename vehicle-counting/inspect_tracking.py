import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
vehicle_ids = [
    class_id
    for class_id, name in model.names.items()
    if name == "car"
]

capture = cv2.VideoCapture("traffic.mp4")
previous_x_by_id = {}
counted_ids = set()
right_to_left_count = 0
left_to_right_count = 0

for frame_number in range(1, 301):
    ok, frame = capture.read()
    if not ok:
        break

    result = model.track(frame, imgsz=640, persist=True, tracker="bytetrack.yaml", classes=vehicle_ids, verbose=False)[0]

    track_ids = result.boxes.id
    if track_ids is None:
        continue

    ids = track_ids.int().tolist()
    centers_x = result.boxes.xywh[:, 0].tolist()

    for track_id, center_x in zip(ids, centers_x):
        if track_id in counted_ids:
            continue

        previous_x = previous_x_by_id.get(track_id)

        if previous_x is not None:
            if previous_x > 300 >= center_x:
                right_to_left_count += 1
                print(f"프레임 {frame_number}, ID {track_id}: 오른쪽 → 왼쪽 통과")
                counted_ids.add(track_id)
            elif previous_x < 300 < center_x:
                left_to_right_count += 1
                print(f"프레임 {frame_number}, ID {track_id}: 왼쪽 → 오른쪽 통과")
                counted_ids.add(track_id)

        previous_x_by_id[track_id] = center_x

capture.release()

print(f"오른쪽 → 왼쪽 합계: {right_to_left_count}대")
print(f"왼쪽 → 오른쪽 합계: {left_to_right_count}대")
