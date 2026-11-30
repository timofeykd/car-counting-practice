from ultralytics import YOLO, RTDETR
import json
import os
import time


results_file = "runs_compare/results.json"
images_dir = "data/valid/images"
max_images = 30
image_size = 640
confidence = 0.35


with open(results_file, "r", encoding="utf-8") as f:
    results = json.load(f)

images = []

for file_name in os.listdir(images_dir):
    lower_name = file_name.lower()

    if lower_name.endswith(".jpg") or lower_name.endswith(".jpeg") or lower_name.endswith(".png"):
        images.append(os.path.join(images_dir, file_name))

images.sort()
images = images[:max_images]

for row in results:
    model_name = row["model"]
    weights = row["weights"]

    print("Проверяю скорость:", model_name)

    if model_name.startswith("rtdetr"):
        model = RTDETR(weights)
    else:
        model = YOLO(weights)

    if len(images) > 0:
        model(images[0], imgsz=image_size, conf=confidence, verbose=False)

    start_time = time.time()

    for image_path in images:
        model(image_path, imgsz=image_size, conf=confidence, verbose=False)

    work_time = time.time() - start_time
    fps = len(images) / work_time
    ms_per_image = work_time / len(images) * 1000

    row["speed_test_images"] = len(images)
    row["inference_time_seconds"] = work_time
    row["inference_fps"] = fps
    row["inference_ms_per_image"] = ms_per_image

    print(model_name, "fps =", round(fps, 2), "ms =", round(ms_per_image, 2))

    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

print("Готово. Скорость добавлена в " + results_file)
