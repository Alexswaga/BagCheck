// На GitHub Pages модель исполняется на устройстве пользователя.
const browserMode =
  location.hostname.endsWith(".github.io") || location.search === "?static";
const sessions = {};
function session(name) {
  if (!sessions[name]) {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = new URL("web/", document.baseURI).href;
    sessions[name] = ort.InferenceSession.create("models/" + name + ".onnx", {
      executionProviders: ["wasm"],
    }).catch((e) => {
      delete sessions[name];
      throw e;
    });
  }
  return sessions[name];
}
// Крупнейшая связная область, подходящая по форме.
function region(mask, w, h, accept) {
  const queue = new Int32Array(mask.length);
  let best = 0,
    box = null;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    let left = w,
      right = 0,
      top = h,
      bottom = 0,
      n = 1;
    mask[i] = 0;
    queue[0] = i;
    for (let j = 0; j < n; j++) {
      const k = queue[j],
        x = k % w,
        y = Math.floor(k / w);
      left = Math.min(left, x);
      right = Math.max(right, x + 1);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y + 1);
      for (let p of [k - w, k + w, x ? k - 1 : -1, x < w - 1 ? k + 1 : -1]) {
        if (mask[p]) {
          mask[p] = 0;
          queue[n++] = p;
        }
      }
    }
    const a = right - left,
      b = bottom - top;
    if (n > best && accept(a, b, n / (a * b))) {
      best = n;
      box = [left / w, top / h, right / w, bottom / h];
    }
  }
  return box;
}
function contours(im) {
  const ratio = Math.min(1, 1000 / Math.max(im.width, im.height));
  const canvas = document.createElement("canvas"),
    w = (canvas.width = Math.round(im.width * ratio)),
    h = (canvas.height = Math.round(im.height * ratio));
  const c = canvas.getContext("2d");
  c.drawImage(im, 0, 0, w, h);
  const rgba = c.getImageData(0, 0, w, h).data;
  const red = new Uint8Array(w * h),
    subject = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const r = rgba[i * 4],
      g = rgba[i * 4 + 1],
      b = rgba[i * 4 + 2];
    red[i] = r > 32 && r > 1.3 * g && r > 1.1 * b;
    subject[i] =
      Math.max(r, g, b) - Math.min(r, g, b) > 36 || Math.max(r, g, b) < 142;
  }
  const ref = region(
    red,
    w,
    h,
    (a, b, fill) =>
      a * b > 0.003 * w * h &&
      a * b < 0.17 * w * h &&
      a / b > 0.63 &&
      a / b < 0.79 &&
      fill > 0.62,
  );
  let bag =
    ref &&
    region(
      subject,
      w,
      h,
      (a, b, fill) =>
        a * b > 0.14 * w * h && a * b < 0.97 * w * h && fill > 0.5,
    );
  if (
    bag &&
    !(bag[0] < ref[0] && bag[1] < ref[1] && bag[2] > ref[2] && bag[3] > ref[3])
  )
    bag = null;
  return { ref, bag };
}
async function browserDetect(im) {
  const fallback = contours(im);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 320;
  const c = canvas.getContext("2d"),
    scale = 320 / Math.max(im.width, im.height);
  const w = Math.round(scale * im.width),
    h = Math.round(scale * im.height),
    x = Math.floor((320 - w) / 2),
    y = Math.floor((320 - h) / 2);
  c.fillStyle = "#727272";
  c.fillRect(0, 0, 320, 320);
  c.drawImage(im, x, y, w, h);
  const pixels = c.getImageData(0, 0, 320, 320).data,
    N = 320 * 320,
    input = new Float32Array(3 * N);
  for (let k = 0; k < 3; k++)
    for (let i = 0; i < N; i++) input[k * N + i] = pixels[i * 4 + k] / 255;
  try {
    const tensor = new ort.Tensor("float32", input, [1, 3, 320, 320]);
    for (const name of ["bag", "yolo26n"]) {
      const net = await session(name);
      const output = await net.run({ images: tensor });
      const data = output.output0.data;
      for (let i = 0; i < data.length; i += 6) {
        if (
          name === "bag"
            ? data[i + 4] < 0.2
            : data[i + 4] < 0.25 || ![24, 26, 28].includes(data[i + 5])
        )
          continue;
        const bag = [
          (data[i] - x) / w,
          (data[i + 1] - y) / h,
          (data[i + 2] - x) / w,
          (data[i + 3] - y) / h,
        ].map((v) => Math.max(0, Math.min(1, v)));
        return { bag, ref: fallback.ref, method: "YOLO" };
      }
    }
  } catch (e) {
    console.error(e);
  }
  return { ...fallback, method: fallback.bag ? "Контур" : "Вручную" };
}
