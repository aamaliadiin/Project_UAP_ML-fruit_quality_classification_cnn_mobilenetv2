"""Memuat model dari folder model/ lalu menghasilkan prediksi + Grad-CAM.

Kontrak input (lihat model/model_config.json): RGB 0-255, 224x224, float32.
Normalisasi sudah ada di dalam model, jadi di sini tidak dibagi 255.
"""
import io
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"

_lock = threading.Lock()
_models = {}


def read_json(name):
    return json.loads((MODEL_DIR / name).read_text(encoding="utf-8"))


CONFIG = read_json("model_config.json")
CLASSES = read_json(CONFIG.get("label_map", "label_map.json"))["classes"]
INPUT_SIZE = int(CONFIG["input"]["height"])
MODEL_NAMES = list(CONFIG["models"].keys())
DEFAULT_MODEL = next(
    (n for n, m in CONFIG["models"].items() if m["file"] == CONFIG.get("best_model")),
    MODEL_NAMES[0],
)
DEFAULT_THRESHOLD = float(CONFIG.get("suggested_confidence_threshold", 0.7))


def _get(name):
    """Model dan model Grad-CAM dimuat sekali lalu disimpan di memori."""
    with _lock:
        if name not in _models:
            import keras

            info = CONFIG["models"][name]
            model = keras.models.load_model(MODEL_DIR / info["file"], compile=False)
            cam_model = keras.Model(
                model.inputs, [model.get_layer(info["gradcam_layer"]).output, model.output]
            )
            _models[name] = (model, cam_model)
        return _models[name]


def open_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)  # foto HP sering tersimpan miring
    return img.convert("RGB")


def _jet(v):
    """Colormap 'jet' sederhana tanpa matplotlib. v: array 0..1."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def predict(img: Image.Image, model_name: str, with_cam: bool = True):
    import tensorflow as tf

    model_name = model_name if model_name in CONFIG["models"] else DEFAULT_MODEL
    _, cam_model = _get(model_name)

    x = np.asarray(img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR), dtype=np.float32)[None]
    xt = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        conv_out, preds = cam_model(xt, training=False)
        top = int(tf.argmax(preds[0]))
        score = preds[:, top]
    probs = preds[0].numpy().astype(float)

    cam_img = None
    if with_cam:
        grads = tape.gradient(score, conv_out)
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1)).numpy()
        cam = cam / (cam.max() + 1e-8)
        cam_img = cam

    order = np.argsort(-probs)
    return {
        "model": model_name,
        "index": top,
        "label": CLASSES[top],
        "confidence": float(probs[top]),
        "top3": [
            {"label": CLASSES[int(i)]["display_name"], "p": float(probs[int(i)])} for i in order[:3]
        ],
        "cam": cam_img,
    }


def overlay(img: Image.Image, cam, size=360, alpha=0.42) -> Image.Image:
    # model melihat gambar yang di-resize (bukan di-crop), jadi heatmap juga mengikuti resize
    base_resized = img.resize((size, size), Image.BILINEAR)
    c = Image.fromarray(np.uint8(cam * 255)).resize((size, size), Image.BILINEAR)
    heat = _jet(np.asarray(c, dtype=np.float32) / 255.0)
    out = (1 - alpha) * np.asarray(base_resized, dtype=np.float32) / 255.0 + alpha * heat
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255))


def thumb(img: Image.Image, size=360) -> Image.Image:
    return img.resize((size, size), Image.BILINEAR)
