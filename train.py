"""Обучение BagCheck. В CSV находятся ссылки на 94 изображения Open Images."""

import csv
import io
import shutil
from pathlib import Path
import requests
from PIL import Image, ImageOps
from ultralytics import YOLO

root = Path(__file__).resolve().parent
dataset = root / "dataset"
models = root / "models"


def download_images():
    # Готовые рамки хранятся в labels. Сами снимки загружаются один раз.
    with open(dataset / "dataset.csv", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            folder = dataset / "images" / row["split"]
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / (row["id"] + ".jpg")
            if not path.exists():
                response = requests.get(row["source"], timeout=45)
                response.raise_for_status()
                image = ImageOps.exif_transpose(
                    Image.open(io.BytesIO(response.content))
                ).convert("RGB")
                image.thumbnail((1024, 1024))
                image.save(path, quality=94)


if __name__ == "__main__":
    download_images()
    settings = dict(
        data=str(dataset / "data.yaml"),
        imgsz=320,
        batch=8,
        workers=0,
        device="cpu",
        plots=False,
        project=str(root / "runs"),
    )
    # Дообучаем YOLO на одном классе luggage.
    model = YOLO(models / "yolo26n.pt")
    model.train(
        **settings,
        name="bag",
        epochs=15,
        freeze=10,
        seed=42,
        mosaic=0.15,
        scale=0.2,
        close_mosaic=4,
    )
    # Выбираем лучший результат по val и проверяем отдельно на test.
    shutil.copy(model.trainer.best, models / "bag.pt")
    best = YOLO(models / "bag.pt")
    result = best.val(**settings, split="test", name="evaluation")
    print(f"mAP50 = {result.box.map50:.4f}")
    # Экспорт для браузера.
    best.export(format="onnx", imgsz=320, simplify=False, opset=17)
