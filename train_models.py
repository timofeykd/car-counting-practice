from ultralytics import YOLO, RTDETR
import csv
import json
import os
import time


data_file = "data.yaml"
results_file = "runs_compare/results.json"
epochs_count = 10
image_size = 640
batch_size = 4

models = [
    {"name": "yolov8n", "file": "yolov8n.pt", "type": "yolo"},
    {"name": "yolov9t", "file": "yolov9t.pt", "type": "yolo"},
    {"name": "yolov10n", "file": "yolov10n.pt", "type": "yolo"},
    {"name": "yolo11n", "file": "yolo11n.pt", "type": "yolo"},
    {"name": "rtdetr_l", "file": "rtdetr-l.pt", "type": "rtdetr"},
]

results = []
old_results = {}

os.makedirs("runs_compare", exist_ok=True)

if os.path.exists(results_file):
    with open(results_file, "r", encoding="utf-8") as f:
        old_data = json.load(f)

    for row in old_data:
        old_results[row["model"]] = row


def find_best_model(model_name):
    paths = [
        "runs_compare/" + model_name + "/weights/best.pt",
        "runs/detect/runs_compare/" + model_name + "/weights/best.pt",
    ]

    for path in paths:
        if os.path.exists(path):
            return path

    return ""


def read_saved_metrics(item, best_model):
    csv_path = "runs/detect/runs_compare/" + item["name"] + "/results.csv"

    if not os.path.exists(csv_path):
        return None

    rows = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    if len(rows) == 0:
        return None

    last_row = rows[-1]
    model_size = os.path.getsize(best_model) / 1024 / 1024

    row = {
        "model": item["name"],
        "weights": best_model,
        "epochs": int(float(last_row["epoch"])),
        "image_size": image_size,
        "batch": batch_size,
        "train_time_seconds": float(last_row["time"]),
        "model_size_mb": model_size,
        "map50": float(last_row["metrics/mAP50(B)"]),
        "map50_95": float(last_row["metrics/mAP50-95(B)"]),
        "precision": float(last_row["metrics/precision(B)"]),
        "recall": float(last_row["metrics/recall(B)"])
    }

    return row


def save_results():
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)


for item in models:
    best_model = find_best_model(item["name"])

    if item["name"] in old_results and best_model != "":
        print("Модель уже обучена, пропускаю:", item["name"])

        row = old_results[item["name"]]
        row["weights"] = best_model
        row["model_size_mb"] = os.path.getsize(best_model) / 1024 / 1024

        results.append(row)
        save_results()
        continue

    if best_model != "":
        print("Нашел готовые веса, добавляю результат без обучения:", item["name"])

        row = read_saved_metrics(item, best_model)

        if row is not None:
            results.append(row)
            save_results()
            continue

    print("Обучаю модель:", item["name"])

    if item["type"] == "rtdetr":
        model = RTDETR(item["file"])
    else:
        model = YOLO(item["file"])

    start_time = time.time()

    model.train(
        data=data_file,
        epochs=epochs_count,
        imgsz=image_size,
        batch=batch_size,
        project="runs_compare",
        name=item["name"],
        exist_ok=True
    )

    train_time = time.time() - start_time

    print("Проверяю модель:", item["name"])
    metrics = model.val(data=data_file, imgsz=image_size)

    best_model = ""

    if model.trainer is not None:
        save_dir = str(model.trainer.save_dir)
        possible_model = save_dir + "/weights/best.pt"

        if os.path.exists(possible_model):
            best_model = possible_model

    if best_model == "":
        best_model = find_best_model(item["name"])

    model_size = 0

    if os.path.exists(best_model):
        model_size = os.path.getsize(best_model) / 1024 / 1024

    row = {
        "model": item["name"],
        "weights": best_model,
        "epochs": epochs_count,
        "image_size": image_size,
        "batch": batch_size,
        "train_time_seconds": train_time,
        "model_size_mb": model_size,
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr)
    }

    results.append(row)
    save_results()

print("Готово. Результаты сохранены в " + results_file)
