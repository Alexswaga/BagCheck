import os, io
from pathlib import Path

os.chdir(Path(__file__).parent)
os.environ["YOLO_OFFLINE"] = "true"
from fastapi import FastAPI, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn, cv2, numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

app = FastAPI(title="BagCheck")
model = YOLO("models/bag.pt")
fallback = YOLO("models/yolo26n.pt")


@app.get("/")
def home():
    return FileResponse("index.html")


app.mount("/examples", StaticFiles(directory="examples"))
app.mount("/web", StaticFiles(directory="web"))


def outline(im, ref):
    # Резервный контур предмета на однородном фоне.
    if not ref:
        return None
    w, h = im.size
    a = np.array(im)
    if np.std(np.concatenate((a[:6], a[-6:]), axis=0), axis=(0, 1)).max() > 28:
        return None
    edges = cv2.Canny(cv2.GaussianBlur(a, (5, 5), 0), 18, 50)
    mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    for ct in sorted(
        cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
        reverse=True,
    ):
        x, y, b, d = cv2.boundingRect(ct)
        rect = [x / w, y / h, (x + b) / w, (y + d) / h]
        if (
            b * d > 0.14 * w * h
            and cv2.contourArea(ct) > 0.56 * b * d
            and rect[0] < ref[0] < ref[2] < rect[2]
            and rect[1] < ref[1] < ref[3] < rect[3]
        ):
            return rect
    return None


# Ищем бордовую обложку по цвету и пропорциям.
def cover(im):
    hsv = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    mask = (((h < 12) | (h > 155)) & (s > 60) & (v > 32)).astype("uint8") * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    candidates = []
    W, H = im.size
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        x, y, w, b = cv2.boundingRect(contour)
        if (
            0.003 < w * b / W / H < 0.17
            and 0.63 < w / b < 0.79
            and cv2.contourArea(contour) > 0.77 * w * b
        ):
            candidates.append((w * b, [x / W, y / H, (x + w) / W, (y + b) / H]))
    return max(candidates)[1] if candidates else None


@app.post("/detect")
async def detect(request: Request):
    try:
        im = Image.open(io.BytesIO(await request.body()), formats=["JPEG", "PNG"])
        if im.width * im.height > 30000000:
            raise ValueError()
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1500, 1500))
    except Exception:
        raise HTTPException(400, "Выберите JPG или PNG до 30 Мп")
    # Ищем багаж нашей моделью. Если она не нашла объект, пробуем стандартную YOLO.
    r = model.predict(im, conf=0.2, imgsz=320, device="cpu", verbose=False)[0]
    if not len(r.boxes):
        r = fallback.predict(
            im, classes=[24, 26, 28], conf=0.25, imgsz=640, device="cpu", verbose=False
        )[0]
    ref = cover(im)
    bag = r.boxes.xyxyn[0].tolist() if len(r.boxes) else outline(im, ref)
    return dict(
        bag=bag, ref=ref, method="YOLO" if len(r.boxes) else "OpenCV" if bag else ""
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8027)
