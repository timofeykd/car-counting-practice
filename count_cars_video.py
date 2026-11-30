from ultralytics import YOLO
import cv2
import json
import os
import time


model_path = "runs/detect/runs_compare/yolov8n/weights/best.pt"
video_path = "video.mp4"
result_video_path = "result_video.mp4"
result_json_path = "video_result.json"
model_name = "yolov8n"

confidence = 0.35
line_y = 360

car_classes = [0, 1, 2, 3]

if not os.path.exists(model_path):
    print("Не найдена модель:", model_path)
    raise SystemExit

if not os.path.exists(video_path):
    print("Не найдено видео:", video_path)
    print("Положи видео в папку проекта и назови его video.mp4")
    raise SystemExit

model = YOLO(model_path)

cap = cv2.VideoCapture(video_path)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps == 0:
    fps = 25

if width == 0 or height == 0:
    print("Не получилось открыть видео:", video_path)
    raise SystemExit

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(result_video_path, fourcc, fps, (width, height))

old_centers = {}
next_id = 1
count = 0
frame_number = 0
start_time = time.time()


def distance(a, b):
    x1, y1 = a
    x2, y2 = b
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


while True:
    ok, frame = cap.read()

    if not ok:
        break

    frame_number = frame_number + 1

    result = model(frame, conf=confidence, verbose=False)[0]
    new_centers = {}

    for box in result.boxes:
        cls = int(box.cls[0])

        if cls not in car_classes:
            continue

        x1, y1, x2, y2 = box.xyxy[0]
        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)

        score = float(box.conf[0])

        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        found_id = None
        best_dist = 999999

        for old_id in old_centers:
            d = distance((center_x, center_y), old_centers[old_id])

            if d < best_dist and d < 80:
                best_dist = d
                found_id = old_id

        if found_id is None:
            found_id = next_id
            next_id = next_id + 1

        if found_id in old_centers:
            old_y = old_centers[found_id][1]

            if old_y < line_y and center_y >= line_y:
                count = count + 1

        new_centers[found_id] = (center_x, center_y)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (center_x, center_y), 4, (0, 0, 255), -1)
        cv2.putText(frame, str(found_id) + " " + str(round(score, 2)), (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    old_centers = new_centers

    cv2.line(frame, (0, line_y), (width, line_y), (255, 0, 0), 2)
    cv2.putText(frame, "Cars: " + str(count), (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    out.write(frame)

cap.release()
out.release()

work_time = time.time() - start_time

info = {
    "video": video_path,
    "result_video": result_video_path,
    "model_name": model_name,
    "model": model_path,
    "frames": frame_number,
    "cars_count": count,
    "work_time_seconds": work_time,
    "fps_processing": frame_number / work_time,
    "confidence": confidence,
    "line_y": line_y
}

with open(result_json_path, "w", encoding="utf-8") as f:
    json.dump(info, f, ensure_ascii=False, indent=4)

print("Готово")
print("Машин посчитано:", count)
print("Видео:", result_video_path)
print("JSON:", result_json_path)
