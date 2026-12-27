import csv
import shutil
from io import BytesIO
from pathlib import Path
import requests
from PIL import Image, ImageOps
from ultralytics import YOLO

root = Path(__file__).resolve().parent
dataset = root / "dataset"
models = root / "models"

def download_images():
    with open(dataset / "dataset.csv", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            path = dataset / "images" / row["split"] / (row["id"] + ".jpg")
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            response = requests.get(row["source"], timeout=45)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content))
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((1024, 1024))
            image.save(path, quality=94)

if __name__ == "__main__":
    download_images()
    settings = dict(data=str(dataset / "data.yaml"), imgsz=320, batch=8,
                    workers=0, device="cpu", plots=False, project=str(root / "runs"))

    model = YOLO(models / "yolo26n.pt")
    model.train(**settings, name="bag", epochs=15, freeze=10, seed=42,
                mosaic=0.15, scale=0.2, close_mosaic=4)

    shutil.copy(model.trainer.best, models / "bag.pt")
    best = YOLO(models / "bag.pt")
    result = best.val(**settings, split="test", name="evaluation")
    print(f"mAP50 = {result.box.map50:.4f}")
    best.export(format="onnx", imgsz=320, simplify=False, opset=17)
