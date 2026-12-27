import os
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

os.chdir(Path(__file__).resolve().parent)
os.environ["YOLO_OFFLINE"] = "true"
from ultralytics import YOLO

app = FastAPI(title="BagCheck")
app.mount("/examples", StaticFiles(directory="examples"))
app.mount("/web", StaticFiles(directory="web"))
model = YOLO("models/bag.pt")
fallback = YOLO("models/yolo26n.pt")

@app.get("/")
def home():
    return FileResponse("index.html")

def contours(mask, size):
    kernel = np.ones((size, size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(shapes, key=cv2.contourArea, reverse=True)

def cover(image):
    height, width = image.shape[:2]
    hue, saturation, brightness = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    red = ((hue < 12) | (hue > 155)) & (saturation > 60) & (brightness > 32)
    candidates = []
    for shape in contours(red.astype("uint8"), 5):
        x, y, w, h = cv2.boundingRect(shape)
        area = w * h
        if 0.003 < area / width / height < 0.17 and 0.63 < w / h < 0.79:
            if cv2.contourArea(shape) > 0.77 * area:
                box = [x / width, y / height, (x + w) / width, (y + h) / height]
                candidates.append((area, box))
    if candidates:
        return max(candidates)[1]

def outline(image, ref):
    height, width = image.shape[:2]
    border = np.vstack((image[:6], image[-6:]))
    if not ref or border.std(axis=(0, 1)).max() > 28:
        return None
    edges = cv2.Canny(cv2.GaussianBlur(image, (5, 5), 0), 18, 50)
    for shape in contours(edges, 13):
        x, y, w, h = cv2.boundingRect(shape)
        if w * h <= 0.14 * width * height or cv2.contourArea(shape) <= 0.56 * w * h:
            continue
        left, right = x / width, (x + w) / width
        top, bottom = y / height, (y + h) / height
        if left < ref[0] < ref[2] < right and top < ref[1] < ref[3] < bottom:
            return [left, top, right, bottom]

@app.post("/detect")
async def detect(request: Request):
    try:
        photo = Image.open(BytesIO(await request.body()), formats=["JPEG", "PNG"])
        if photo.width * photo.height > 30_000_000:
            raise ValueError()
        photo = ImageOps.exif_transpose(photo).convert("RGB")
        photo.thumbnail((1500, 1500))
    except Exception:
        raise HTTPException(400, "Выберите JPG или PNG до 30 Мп")

    boxes = model.predict(photo, conf=0.2, imgsz=320, device="cpu", verbose=False)[0].boxes
    if not len(boxes):
        boxes = fallback.predict(photo, classes=[24, 26, 28], conf=0.25,
                                 imgsz=640, device="cpu", verbose=False)[0].boxes
    image = np.array(photo)
    ref = cover(image)
    if len(boxes):
        return dict(bag=boxes.xyxyn[0].tolist(), ref=ref, method="YOLO")
    bag = outline(image, ref)
    return dict(bag=bag, ref=ref, method="OpenCV" if bag else "")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8027)
