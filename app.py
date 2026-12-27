from pydantic import BaseModel
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

root = Path(__file__).resolve().parent
cv2.setNumThreads(1)
app = FastAPI(title="BagCheck")
app.mount("/examples", StaticFiles(directory=root / "examples"))
options = ort.SessionOptions()
options.intra_op_num_threads = 1
model = ort.InferenceSession(root / "models/bag.onnx", options, providers=["CPUExecutionProvider"])

airlines = [
    ['S7 Airlines', 'Эконом', [55, 40, 23], 10, 'https://www.s7.ru/ru/pages/bagazh/norma-provoza-bagazha/'],
    ['Уральские авиалинии', 'Эконом', [55, 40, 25], 10, 'https://www.uralairlines.ru/tariffs/'],
    ['Utair', 'Минимум', [40, 30, 20], 5, 'https://www.utair.ru/support/3/gabarity_i_ves_ruchnoj_kladi'],
    ['Smartavia', 'Все тарифы', [40, 30, 20], 10, 'https://cdn.flysmartavia.com/faq/hand-luggage/norms-hand-luggage/hand-luggage-allowance/'],
    ['Red Wings', 'Стандартная норма', [40, 30, 20], 5, 'https://flyredwings.com/baggage/ruchnaya-klad/'],
    ['Red Wings', 'Увеличенная норма', [55, 40, 25], 10, 'https://flyredwings.com/baggage/ruchnaya-klad/'],
]

@app.get("/airlines")
def profiles():
    return airlines

@app.get("/")
def home():
    return FileResponse(root / "index.html")

def rectangles(mask, size):
    kernel = np.ones((size, size), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    shapes, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for shape in sorted(shapes, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(shape)
        yield x, y, w, h, cv2.contourArea(shape) / (w * h)

def find_passport(image):
    hue, saturation, light = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    red = ((hue < 12) | (hue > 155)) & (saturation > 60) & (light > 32)
    candidates = []
    for x, y, w, h, fill in rectangles(red.astype("uint8"), 5):
        if 0.003 < w * h / red.size < 0.17 and 0.63 < w / h < 0.79 and fill > 0.77:
            candidates.append((x, y, w, h))
    return max(candidates, key=lambda box: box[2] * box[3], default=None)

def outline(image, passport):
    if np.vstack((image[:6], image[-6:])).std(axis=(0, 1)).max() > 28:
        return None
    px, py, pw, ph = passport
    edges = cv2.Canny(cv2.GaussianBlur(image, (5, 5), 0), 18, 50)
    for x, y, w, h, fill in rectangles(edges, 13):
        if w * h > 0.14 * edges.size and fill > 0.56:
            if x < px and y < py and px + pw < x + w and py + ph < y + h:
                return w, h

def find_bag(image, passport):
    height, width = image.shape[:2]
    scale = 320 / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (320 - w) // 2, (320 - h) // 2
    frame = np.full((320, 320, 3), 114, dtype=np.uint8)
    frame[y:y+h, x:x+w] = cv2.resize(image, (w, h))
    tensor = frame.transpose(2, 0, 1)[None].astype(np.float32) / 255
    left, top, right, bottom, score, _ = model.run(None, {"images": tensor})[0][0, 0]
    if score < 0.2:
        return outline(image, passport)
    box = [(left - x) / w, (top - y) / h, (right - x) / w, (bottom - y) / h]
    left, top, right, bottom = np.clip(box, 0, 1).tolist()
    return (right - left) * width, (bottom - top) * height

@app.post("/detect")
async def detect(request: Request):
    try:
        photo = Image.open(BytesIO(await request.body()), formats=["JPEG", "PNG"])
        if photo.width * photo.height > 30_000_000:
            raise ValueError()
        photo.thumbnail((1500, 1500))
        image = np.array(ImageOps.exif_transpose(photo).convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Выберите JPG или PNG до 30 Мп")

    passport = find_passport(image)
    if not passport:
        return {"error": "паспорт"}
    bag = find_bag(image, passport)
    if not bag:
        return {"error": "багаж"}
    width, height = bag
    _, _, passport_width, passport_height = passport
    return {"dims": [8.8 * width / passport_width, 12.5 * height / passport_height]}

class Measurement(BaseModel):
    front: tuple[float, float]
    side: tuple[float, float]
    weight: float = 0

@app.post("/measure")
def measure(data: Measurement):
    width, h1 = data.front
    depth, h2 = data.side
    if min(width, depth, h1, h2) <= 0 or abs(h1 - h2) > 0.1 * max(h1, h2):
        return {"warning": "Высоты не совпадают. Пересними оба ракурса."}
    size = [(h1 + h2) / 2, width, depth]
    sides = sorted(size, reverse=True)
    results = []
    for _, _, limits, max_weight, _ in airlines:
        excess = max(a - b for a, b in zip(sides, limits))
        issues = []
        if excess > 0.000001:
            issues.append(f"Превышение по размеру до {max(0.1, excess):.1f} см".replace(".", ","))
        if data.weight > max_weight:
            issues.append(f"Перевес {data.weight - max_weight:.1f} кг".replace(".", ","))
        results.append(issues)
    return {"size": size, "results": results}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8039)
