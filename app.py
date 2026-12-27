"""Cek Buah, versi Streamlit.

Jalankan dari folder proyek:
    python -m pdm run streamlit run app.py      (atau: python -m pdm run app)

Butuh hasil notebook di model/ (model .keras, label_map.json, model_config.json).
Laporan di reports/ dan foto contoh di data/demo/ dipakai bila ada.
Riwayat versi ini disimpan di data/riwayat_streamlit/, terpisah dari versi Flask di web/.
"""

import base64
import csv
import io
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
REPORT_DIR = ROOT / "reports"
DEMO_DIR = ROOT / "data" / "demo"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

WARNA = {"apple": "#d8473b", "banana": "#e2b021", "guava": "#86ad3f", "lime": "#6fa834", "orange": "#ee8420"}


def read_json(name):
    return json.loads((MODEL_DIR / name).read_text(encoding="utf-8"))


CONFIG = read_json("model_config.json")
CLASSES = read_json(CONFIG.get("label_map", "label_map.json"))["classes"]
LABEL = {c["label"]: c for c in CLASSES}
BUAH = {}
for _c in CLASSES:
    BUAH.setdefault(_c["fruit"], _c["fruit_id"])
INPUT_SIZE = int(CONFIG["input"]["height"])
MODEL_NAMES = list(CONFIG["models"].keys())
DEFAULT_MODEL = next(
    (n for n, m in CONFIG["models"].items() if m["file"] == CONFIG.get("best_model")), MODEL_NAMES[0]
)
DEFAULT_THRESHOLD = float(CONFIG.get("suggested_confidence_threshold", 0.7))


# ------------------------------------------------------------------ model
# Model eksperimen "data asli saja" (tanpa augmentasi) dari source_code/fruit_quality_classification_ori.ipynb
ORI_DIR = MODEL_DIR / "ori"
ORI_FILES = {"CNN custom": "cnn_fruitnet_ori.keras", "MobileNetV2": "mobilenetv2_fruitnet_ori.keras"}


def ori_tersedia():
    return all((ORI_DIR / f).exists() for f in ORI_FILES.values())


def load_model(name, ori=False):
    """Dipanggil lewat st.cache_resource di app.py supaya model dimuat sekali saja."""
    import keras

    info = CONFIG["models"][name]
    path = ORI_DIR / ORI_FILES[name] if ori else MODEL_DIR / info["file"]
    model = keras.models.load_model(path, compile=False)
    return keras.Model(model.inputs, [model.get_layer(info["gradcam_layer"]).output, model.output])


def open_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    return ImageOps.exif_transpose(img).convert("RGB")


def _jet(v):
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def predict(cam_model, img: Image.Image):
    """Input RGB 0-255 224x224 float32 (normalisasi ada di dalam model)."""
    import tensorflow as tf

    x = tf.convert_to_tensor(np.asarray(img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR), dtype=np.float32)[None])
    with tf.GradientTape() as tape:
        conv_out, preds = cam_model(x, training=False)
        top = int(tf.argmax(preds[0]))
        score = preds[:, top]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1)).numpy()
    cam = cam / (cam.max() + 1e-8)
    probs = preds[0].numpy().astype(float)
    order = np.argsort(-probs)
    return {
        "label": CLASSES[top],
        "confidence": float(probs[top]),
        "top3": [{"label": CLASSES[int(i)]["display_name"], "p": float(probs[int(i)])} for i in order[:3]],
        "cam": cam,
    }


# Cek "foto buah atau bukan", terpisah dari model 10 kelas (yang selalu memilih salah satu buah).
# Fitur diambil dari MobileNetV2 bawaan ImageNet (belum dilatih ulang, jadi masih mengenal benda umum),
# lalu regresi logistik kecil di model/cek_buah.npz memberi peluang "ini foto buah". Regresi itu dilatih dengan
# 100 foto data train FruitNet (plus versi cerminnya) sebagai buah dan 8.876 foto bukan buah (orang, wajah,
# potongan badan, hewan, benda, ruangan) dari Imagenette, Caltech-101, dan PASCAL VOC 2007. Foto data/demo
# tidak dipakai sama sekali. Di bawah BATAS_BUAH dianggap bukan buah.
CEK_FITUR_PATH = MODEL_DIR / "mobilenetv2_imagenet_notop.h5"
CEK_BUAH_PATH = MODEL_DIR / "cek_buah.npz"


def _cek_buah():
    if not (CEK_FITUR_PATH.exists() and CEK_BUAH_PATH.exists()):
        return None
    import keras
    net = keras.applications.MobileNetV2(include_top=False, weights=str(CEK_FITUR_PATH),
                                         input_shape=(224, 224, 3), pooling="avg")
    z = np.load(CEK_BUAH_PATH)
    return {"net": net, "w": z["w"].astype(np.float32), "b": float(z["b"]), "batas": float(z["batas"])}


def skor_buah(img, cek):
    """Peluang 0-1 bahwa foto ini foto buah; None kalau file cek tidak ada."""
    if cek is None:
        return None
    x = np.asarray(img.resize((224, 224), Image.BILINEAR), np.float32)[None] / 127.5 - 1
    f = cek["net"](x, training=False).numpy()[0]
    f = f / (np.linalg.norm(f) + 1e-8)
    return float(1 / (1 + np.exp(-(f @ cek["w"] + cek["b"]))))


def thumb(img, size=360):
    return img.resize((size, size), Image.BILINEAR)


def overlay(img, cam, size=360, alpha=0.42):
    base = np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    c = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    out = (1 - alpha) * base + alpha * _jet(c)
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255))


def compare(photo: Image.Image, cam_img: Image.Image, x: int) -> Image.Image:
    """Gabungkan foto dan Grad-CAM: kiri garis = Grad-CAM, kanan garis = foto asli."""
    w, h = photo.size
    cut = int(w * x / 100)
    out = photo.copy()
    if cut > 0:
        out.paste(cam_img.crop((0, 0, cut, h)), (0, 0))
        d = ImageDraw.Draw(out)
        d.line([(cut, 0), (cut, h)], fill=(255, 255, 255), width=3)
    return out


def to_data_uri(path_or_img, fmt="JPEG"):
    if isinstance(path_or_img, (bytes, bytearray)):
        return "data:image/jpeg;base64," + base64.b64encode(path_or_img).decode()
    if not isinstance(path_or_img, Image.Image):
        p = Path(path_or_img)
        try:
            return _uri_file(str(p), p.stat().st_mtime)
        except OSError:
            return ""
    if isinstance(path_or_img, Image.Image):
        buf = io.BytesIO()
        path_or_img.save(buf, format=fmt, quality=85)
        data = buf.getvalue()
    else:
        data = Path(path_or_img).read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


# ------------------------------------------------------------------ riwayat (per pengunjung)


# Riwayat dan pengaturan disimpan per pengunjung di st.session_state (memori sesi), bukan di disk server.
# Jadi setelah online, tiap orang cuma melihat riwayatnya sendiri, foto unggahan orang lain tidak tersimpan
# di server, dan semuanya hilang saat halaman di-refresh atau tab ditutup.
BATAS_RIWAYAT = 30          # riwayat paling banyak per pengunjung; yang terlama dibuang
WIB = timezone(timedelta(hours=7))


def _sesi():
    ss = st.session_state
    if "_riwayat" not in ss:
        ss._riwayat, ss._riwayat_next, ss._pengaturan = [], 1, {}
    return ss


def get_setting(key, default=None):
    return _sesi()._pengaturan.get(key, default)


def set_setting(key, value):
    _sesi()._pengaturan[key] = str(value)


def _uri_file(path, mtime):
    """Gambar bawaan aplikasi (bukan riwayat) tidak berubah, jadi hasil base64-nya disimpan."""
    key = (path, mtime)
    if key not in _URI_CACHE:
        if len(_URI_CACHE) > 600:
            _URI_CACHE.clear()
        _URI_CACHE[key] = "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()
    return _URI_CACHE[key]


_URI_CACHE = {}


def settings():
    model = get_setting("model", DEFAULT_MODEL)
    if model not in CONFIG["models"]:
        model = DEFAULT_MODEL
    return {"model": model, "ambang": float(get_setting("ambang", DEFAULT_THRESHOLD))}


def _jpeg(img, quality=85):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _mini(data, size=280):
    """Versi kecil foto riwayat untuk polaroid, supaya data yang dikirim tiap pindah halaman lebih ringan."""
    return _jpeg(open_image(data).resize((size, size), Image.BILINEAR), quality=80)


_MINI_CACHE = {}


def _uri_kecil(path, mtime, size):
    """Gambar bawaan (foto contoh, galeri salah tebak) diperkecil sesuai ukuran tampilnya lalu disimpan."""
    key = (path, mtime, size)
    if key not in _MINI_CACHE:
        if len(_MINI_CACHE) > 600:
            _MINI_CACHE.clear()
        img = open_image(Path(path).read_bytes())
        _MINI_CACHE[key] = "data:image/jpeg;base64," + base64.b64encode(_jpeg(img.resize((size, size), Image.BILINEAR), 80)).decode()
    return _MINI_CACHE[key]


def simpan(img, hasil, model_name, nama_file, sumber, label_asli=None):
    ss = _sesi()
    new_id = ss._riwayat_next
    ss._riwayat_next += 1
    ss._riwayat.append({
        "id": new_id, "waktu": datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S"), "nama_file": nama_file,
        "sumber": sumber, "label_asli": label_asli, "model": model_name, "pred_label": hasil["label"]["label"],
        "keyakinan": hasil["confidence"], "top3": json.dumps(hasil["top3"]), "skor_buah": hasil.get("skor_buah"),
        "img_bytes": _jpeg(thumb(img)), "cam_bytes": _jpeg(overlay(img, hasil["cam"])),
    })
    del ss._riwayat[:-BATAS_RIWAYAT]
    return get(new_id)


def row_dict(r, ambang):
    if "mini_bytes" not in r:   # dibuat sekali saja per foto
        r["mini_bytes"] = _mini(r["img_bytes"])
    d = dict(r)
    lab = LABEL[d["pred_label"]]
    d.update(
        buah=lab["fruit_id"], buah_key=lab["fruit"], kondisi=lab["quality"], warna=WARNA.get(lab["fruit"], "#7a7067"),
        bukan_buah=foto_bukan_buah(d),
        ragu=d["keyakinan"] < ambang or foto_bukan_buah(d), top3=json.loads(d["top3"]) if d.get("top3") else [],
        asli=LABEL.get(d.get("label_asli")), img=d["img_bytes"], cam=d["cam_bytes"],
        mini=r["mini_bytes"],
        tanggal=d["waktu"][:10], jam=d["waktu"][11:16],
    )
    d["benar"] = (d["label_asli"] == d["pred_label"]) if d.get("label_asli") else None
    return d


def get(cid):
    ambang = settings()["ambang"]
    r = next((x for x in _sesi()._riwayat if x["id"] == cid), None)
    return row_dict(r, ambang) if r else None


def semua(limit=None):
    ambang = settings()["ambang"]
    rows = list(reversed(_sesi()._riwayat))
    return [row_dict(r, ambang) for r in (rows[:int(limit)] if limit else rows)]


def hapus_semua():
    _sesi()._riwayat.clear()


# ------------------------------------------------------------------ data pendukung
def contoh_demo():
    """Satu foto acak per jenis buah dari data/demo (data uji yang tidak dipakai saat training).
    Kondisinya diacak, tapi selalu ada yang bagus dan yang busuk."""
    if not DEMO_DIR.exists():
        return []
    per_buah = {}
    for kelas in sorted(p for p in DEMO_DIR.iterdir() if p.is_dir() and p.name in LABEL):
        files = [p for p in kelas.iterdir() if p.suffix.lower() in IMG_EXT]
        if files:
            buah, _, kondisi = kelas.name.rpartition("_")
            per_buah.setdefault(buah, {})[kondisi] = files
    if not per_buah:
        return []
    pilih = {b: random.choice(list(k)) for b, k in per_buah.items()}
    if len(set(pilih.values())) == 1 and len(pilih) > 1:   # semua sama: tukar satu buah ke kondisi lain kalau ada
        for b in random.sample(list(pilih), len(pilih)):
            lain = [k for k in per_buah[b] if k != pilih[b]]
            if lain:
                pilih[b] = lain[0]
                break
    out = [random.choice(per_buah[b][k]) for b, k in pilih.items()]
    random.shuffle(out)
    return out


def read_csv(name):
    p = REPORT_DIR / name
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pct(v, digits=0):
    return "-" if v is None else f"{v * 100:.{digits}f}%".replace(".", ",")


def tgl(s):
    bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    y, m, d = s[:10].split("-")
    return f"{int(d)} {bulan[int(m) - 1]} {y}"


# ==================================================================== ilustrasi buah (SVG)

IKON = {
    "apple": '<path d="M32 18c-8-5-21-2-21 13 0 12 8 25 15 25 3 0 4-1.5 6-1.5s3 1.5 6 1.5c7 0 15-13 15-25 0-15-13-18-21-13z" fill="#d8473b"/> <path d="M20 26c-2 3-3 7-2 11" stroke="#f4a196" stroke-width="3" fill="none" stroke-linecap="round"/> <path d="M32 18c0-5 2-9 5-11" stroke="#6b4a35" stroke-width="3" fill="none" stroke-linecap="round"/> <path d="M35 11c4-4 10-4 13-2-3 5-9 6-13 2z" fill="#5f9a46"/>',
    "banana": '<path d="M12 14c-2 18 8 38 34 40 6 0 9-2 8-4-1-1-4-1-7-1-17-2-27-16-28-34 0-3-2-4-4-4-2 0-3 1-3 3z" fill="#f0c43a"/> <path d="M19 20c2 14 10 24 24 28" stroke="#d9a31d" stroke-width="2.5" fill="none" stroke-linecap="round"/> <path d="M11 15l-1-6c0-1 3-2 4-1l2 5z" fill="#7a6a35"/> <circle cx="52" cy="51" r="2" fill="#5b4a2a"/>',
    "guava": '<path d="M32 10c-6 0-9 6-12 12-4 3-8 9-8 17 0 11 9 17 20 17s20-6 20-17c0-8-4-14-8-17-3-6-6-12-12-12z" fill="#9cc34f"/> <path d="M20 34c0-6 3-10 6-12" stroke="#cde29b" stroke-width="3" fill="none" stroke-linecap="round"/> <path d="M28 10l4-4 4 4" stroke="#5c6b2e" stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/> <circle cx="38" cy="40" r="1.4" fill="#7a9a3a"/><circle cx="28" cy="46" r="1.4" fill="#7a9a3a"/><circle cx="42" cy="30" r="1.2" fill="#7a9a3a"/>',
    "lime": '<path d="M8 34c0-11 11-20 24-20s24 9 24 20-11 20-24 20S8 45 8 34z" fill="#7fb540"/> <path d="M5 34c0-1.5 1.5-3 3.5-3v6C6.5 37 5 35.5 5 34zM59 34c0 1.5-1.5 3-3.5 3v-6c2 0 3.5 1.5 3.5 3z" fill="#6a9a32"/> <path d="M18 26c3-4 8-6 13-6" stroke="#c7e39a" stroke-width="3" fill="none" stroke-linecap="round"/>',
    "orange": '<circle cx="32" cy="36" r="21" fill="#f18a25"/> <path d="M19 30c2-5 6-8 11-9" stroke="#fbc58a" stroke-width="3" fill="none" stroke-linecap="round"/> <circle cx="40" cy="44" r="1.2" fill="#d36d12"/><circle cx="26" cy="46" r="1.2" fill="#d36d12"/><circle cx="44" cy="32" r="1.2" fill="#d36d12"/><circle cx="33" cy="50" r="1.2" fill="#d36d12"/> <path d="M32 15c4-6 10-6 13-4-3 5-9 6-13 4z" fill="#4f8a3a"/> <circle cx="32" cy="16" r="2" fill="#6b5a2a"/>',
}


def ikon(key, size=48):
    return (f'<svg class="fruit-ico" viewBox="0 0 64 64" width="{size}" height="{size}" '
            f'aria-hidden="true">{IKON.get(key, "")}</svg>')


# Muka buah. Titik tengah dan skala muka untuk tiap buah (koordinat viewBox 64x64).
MUKA_POS = {"apple": (32, 37, 1.0), "banana": (27, 37, .78), "guava": (32, 41, .95), "lime": (32, 36, 1.0), "orange": (32, 38, 1.0)}
_T = 'stroke="#2c2620" stroke-width="1.7" fill="none" stroke-linecap="round" stroke-linejoin="round"'
MUKA = {
    # senang: mata bulat (berkedip), senyum, pipi merona
    "senang": ('<ellipse class="eye" cx="-5" cy="-2" rx="1.7" ry="2.3" fill="#2c2620"/>'
               '<ellipse class="eye" cx="5" cy="-2" rx="1.7" ry="2.3" fill="#2c2620"/>'
               f'<path d="M-3.6 3.2Q0 6.6 3.6 3.2" {_T}/>'
               '<ellipse cx="-9" cy="2.6" rx="2.6" ry="1.5" fill="#ff7f7f" opacity=".5"/>'
               '<ellipse cx="9" cy="2.6" rx="2.6" ry="1.5" fill="#ff7f7f" opacity=".5"/>'),
    # lemas: mata sayu, mulut bergelombang, keringat
    "lemas": (f'<path d="M-7.2-2.4q2.2 1.8 4.4 0M2.8-2.4q2.2 1.8 4.4 0" {_T}/>'
              f'<path d="M-7.5-5.2l3.6 1.2M7.5-5.2l-3.6 1.2" {_T} stroke-width="1.3"/>'
              f'<path d="M-3.6 5.2q1.2-1.6 2.4 0t2.4 0t2.4 0" {_T}/>'
              '<path d="M12.5-6c1.4 2 2 3 2 4a2 2 0 0 1-4 0c0-1 .6-2 2-4z" fill="#8fc6e8"/>'),
    # bingung: satu alis naik, mata beda ukuran, mulut zigzag
    "bingung": ('<circle cx="-5" cy="-1.6" r="1.8" fill="#2c2620"/><circle cx="5" cy="-1.6" r="1.3" fill="#2c2620"/>'
                f'<path d="M-7.4-5.6l4.4-1M3-6.4q2-1.6 4.4.2" {_T} stroke-width="1.3"/>'
                f'<path d="M-3.4 4.2l1.7-1.2l1.7 1.2l1.7-1.2l1.7 1.2" {_T}/>'),
    # deg: mata merem rapat, mulut kecil, keringat
    "deg": (f'<path d="M-7.6-3.6l3.4 1.6l-3.4 1.6M7.6-3.6l-3.4 1.6l3.4 1.6" {_T}/>'
            '<ellipse cx="0" cy="4.2" rx="1.4" ry="1.8" fill="#2c2620"/>'
            '<path d="M12.5-7c1.4 2 2 3 2 4a2 2 0 0 1-4 0c0-1 .6-2 2-4z" fill="#8fc6e8"/>'),
}


def ikon_muka(key, size=48, muka="senang"):
    """Ikon buah yang diberi muka. Hanya dipakai di halaman Cek foto, bukan di halaman analisis."""
    x, y, k = MUKA_POS.get(key, (32, 36, 1.0))
    return (f'<svg class="fruit-ico muka-{muka} f-{key}" viewBox="0 0 64 64" width="{size}" height="{size}" aria-hidden="true">'
            f'{IKON.get(key, "")}<g class="face" transform="translate({x} {y}) scale({k})">{MUKA.get(muka, "")}</g></svg>')


LALAT = ('<span class="lalat" aria-hidden="true"><svg viewBox="0 0 20 14" width="14" height="10">'
         '<ellipse cx="6" cy="4" rx="4" ry="3" fill="#dfe9f2" opacity=".9"/><ellipse cx="13" cy="4" rx="4" ry="3" fill="#dfe9f2" opacity=".9"/>'
         '<ellipse cx="9.5" cy="8.5" rx="4" ry="3.3" fill="#3a332c"/><circle cx="13" cy="8" r="1" fill="#c0392b"/></svg></span>')

# Kalimat balon. Sengaja tidak menjanjikan buah aman dimakan: model hanya melihat foto.
BALON = {
    ("apple", "good"): ["Kulitku masih kinclong! Simpan aku di kulkas biar renyahnya awet.",
                        "Masih merah merona nih. Cuci dulu sebelum digigit ya."],
    ("apple", "bad"): ["Yah, aku kelamaan nunggu... pisahin aku dari teman-teman ya.",
                       "Ada memar di badanku. Satu apel busuk bisa bikin yang lain ikut cepat rusak."],
    ("banana", "good"): ["Aku masih segar! Jauhkan aku dari buah lain biar nggak cepat matang.",
                         "Kulitku masih mulus. Gantung aku biar nggak gampang memar."],
    ("banana", "bad"): ["Bintikku udah kebanyakan nih... pisahin aku ya.",
                        "Aku udah lembek dan menghitam. Yang lain jangan ditumpuk sama aku."],
    ("guava", "good"): ["Aku masih kencang dan wangi. Taruh di suhu ruang kalau mau cepat matang.",
                        "Kulitku masih hijau segar. Simpan di kulkas kalau udah matang ya."],
    ("guava", "bad"): ["Aku udah berbercak dan lembek. Jangan dicampur sama yang masih bagus ya.",
                       "Yah, ada bagian yang mulai busuk. Pisahin aku dulu."],
    ("lime", "good"): ["Kulitku masih hijau mulus. Bungkus aku di kulkas biar airnya awet.",
                       "Aku masih segar dan wangi. Siap diperas!"],
    ("lime", "bad"): ["Kulitku udah kusam dan berbercak. Pisahin aku ya.",
                      "Aku udah keriput... jangan ditaruh bareng jeruk nipis lain."],
    ("orange", "good"): ["Aku masih segar! Simpan di tempat sejuk biar kulitku nggak cepat kering.",
                         "Kulitku masih kencang dan cerah. Halo!"],
    ("orange", "bad"): ["Ada bagian yang mulai busuk nih. Pisahin aku, jamur bisa pindah ke jeruk lain.",
                        "Aku udah lewat masanya... jangan dicampur sama yang masih bagus ya."],
}
BALON_RAGU = ["Model cuma kenal apel, pisang, jambu biji, jeruk nipis, dan jeruk. Kalau ini memang salah satunya, coba foto ulang dengan cahaya terang dan buahnya di tengah.",
              "Hmm, foto ini kurang mirip dengan buah yang dikenal model. Kalau ini memang buah, foto sekali lagi di tempat yang terang, buahnya di tengah."]
CATATAN_BUKAN_BUAH = ("Persentase disembunyikan karena hasilnya belum meyakinkan: fotonya kurang mirip buah yang dikenal, "
                      "atau model ragu memilih kelas. Peluang 10 kelas selalu berjumlah 100%, jadi angkanya mudah disalahartikan.")
CATATAN_FOTO_LAIN = ("Tidak ditampilkan karena foto ini dinilai bukan foto buah. Model 10 kelas selalu memilih salah satu buah, "
                     "jadi angkanya tidak berarti untuk foto seperti ini.")
JUDUL_RAGU = "Belum yakin"
SUB_RAGU = "Mungkin ini bukan buah yang dikenal"
JUDUL_BUKAN_BUAH = "Ini bukan buah"
SUB_BUKAN_BUAH = "Model cuma bisa menilai apel, pisang, jambu biji, jeruk nipis, dan jeruk"


# Kalimat penjelasan lama di bawah balon. Dimatikan supaya keterangannya tidak dobel; ubah ke True untuk memunculkannya lagi.
KALIMAT_LAMA = False


def balon(r):
    pilihan = BALON_RAGU if r["ragu"] else BALON.get((r["buah_key"], r["kondisi"]), [""])
    teks = pilihan[int(r["id"]) % len(pilihan)]
    kelas = "balon ragu" if r["ragu"] else "balon"
    return f'<div class="{kelas}"><p>{esc(teks)}</p></div>' if teks else ""


# ==================================================================== tampilan
import html as _html
import time

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Cek Buah", layout="wide", initial_sidebar_state="collapsed")

CSS = """
<style>
:root { --bg:#fbf5ec; --paper:#fffdf8; --ink:#2c2620; --soft:#7b7066; --line:#ebe1d2;
  --good:#4f8a43; --good-bg:#e7f1df; --bad:#bf5232; --bad-bg:#f9e3d8; --sun:#a8741a; --sun-bg:#fcefd3;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif; }
.stApp { background: radial-gradient(circle at 1px 1px, rgba(120,90,50,.07) 1px, transparent 0) 0 0/22px 22px, var(--bg); color: var(--ink); }
header[data-testid="stHeader"] { background: transparent; }
/* halaman berhenti mantap di ujung atas/bawah, tanpa efek mantul dari touchpad */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { overscroll-behavior: none; }
/* scrollbar halaman disembunyikan (halaman tetap bisa di-scroll); bawaan Streamlit muncul-hilang dan terpotong kepala halaman */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] { scrollbar-width: none; -ms-overflow-style: none; }
html::-webkit-scrollbar, body::-webkit-scrollbar, [data-testid="stAppViewContainer"]::-webkit-scrollbar, [data-testid="stMain"]::-webkit-scrollbar { display: none; width: 0; height: 0; }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] { visibility: hidden; height: 0; }
.result p, .result div, .guess p, .hero p, .fstat span, .model p { margin-bottom: 0; }
.result ul, .result li, .mistakes, .mistakes li, .tips, .tips li { margin: 0 !important; }
.result ul.bars { padding: 0 !important; } .bars li { padding: 0 !important; }
.block-container { max-width: clamp(1140px, 80vw, 1500px); padding-top: 1.2rem; padding-bottom: 3rem; }
h1, h2, h3 { font-family: var(--serif) !important; color: var(--ink) !important; letter-spacing: -.01em; }
p, li, label, span { color: var(--ink); }

/* menu atas */
.st-key-navbar { margin-bottom: .6rem; }
/* kepala halaman tetap di atas waktu di-scroll (laptop dan HP) */
[data-testid="stLayoutWrapper"]:has(> .st-key-navbar) { position: sticky !important; top: 0; z-index: 50;
  padding: 12px 0 10px !important; margin-top: -12px;
  background: rgba(251, 245, 236, .95) !important; backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px);
  border-bottom: 1px solid rgba(120, 90, 50, .10); }
@media (max-width: 640px) {
  /* HP: latar kepala halaman dilebarkan sampai tepi layar, logo dan menu tetap sejajar isi halaman */
  [data-testid="stLayoutWrapper"]:has(> .st-key-navbar) { padding: 8px 0 6px !important; margin-top: -8px;
    background: rgb(251, 245, 236) !important; border-bottom: 0;
    box-shadow: 0 0 0 100vmax rgb(251, 245, 236), 0 1px 0 100vmax rgba(120, 90, 50, .14);
    clip-path: inset(0 -1rem -1px -1rem); } /* dipotong pas di tepi isi (1rem), supaya tidak menutupi scrollbar */
}
.st-key-navbar .brand { margin: 0; }
[class*="st-key-nav_"] a, [class*="st-key-nav_"] .stButton > button { min-height: 40px; border-radius: 999px !important; justify-content: center; padding: 4px 14px !important; border: 1px solid var(--line); background: var(--paper); }
[class*="st-key-nav_"] a:hover, [class*="st-key-nav_"] .stButton > button:hover { background: #fff; color: inherit; border-color: var(--line); }
[class*="st-key-nav_"] a p, [class*="st-key-nav_"] a span, [class*="st-key-nav_"] .stButton > button p { color: var(--soft) !important; font-size: .93rem; }
[class*="st-key-nav_"][class*="_on"] a, [class*="st-key-nav_"][class*="_on"] .stButton > button { background: var(--ink) !important; border-color: var(--ink); }
[class*="st-key-nav_"][class*="_on"] a p, [class*="st-key-nav_"][class*="_on"] a span, [class*="st-key-nav_"][class*="_on"] .stButton > button p { color: #fff8ec !important; }
/* begitu menu diklik: pil yang dituju langsung gelap, pil lama kembali terang (sebelum halaman baru datang) */
[class*="st-key-nav_"].tekan .stButton > button { background: var(--ink) !important; border-color: var(--ink); }
[class*="st-key-nav_"].tekan .stButton > button p { color: #fff8ec !important; }
[class*="st-key-nav_"].lepas .stButton > button { background: var(--paper) !important; border-color: var(--line); }
[class*="st-key-nav_"].lepas .stButton > button p { color: var(--soft) !important; }

.brand { display:flex; align-items:center; gap:10px; font-family:var(--serif); font-weight:700; font-size:1.35rem; margin: 0 0 .4rem; }
.brand svg + svg { margin-left:-12px; transform: rotate(12deg); }
.kicker { text-transform:uppercase; letter-spacing:.14em; font-size:.75rem !important; font-weight:600; color:var(--bad) !important; margin:0 0 8px; }
.hero h1 { font-size: 3rem !important; line-height:1.08; margin: 0 0 14px; padding:0; font-weight:700; }
.scribble { color: var(--bad); position: relative; white-space: nowrap; }
.scribble::after { content:""; position:absolute; left:-4px; right:-6px; bottom:-6px; height:14px;
  background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 120 14' preserveAspectRatio='none'%3E%3Cpath d='M2 9c20-6 40-7 58-4s38 4 58-2' fill='none' stroke='%23e8a33a' stroke-width='3.5' stroke-linecap='round'/%3E%3C/svg%3E") no-repeat center/100% 100%; }
.lead { font-size:1.08rem; color:var(--soft) !important; max-width:520px; }
.muted { color: var(--soft) !important; }
.basket { position:relative; height:270px; }
.basket .float { position:absolute; animation: bob 4.5s ease-in-out infinite; filter: drop-shadow(0 10px 10px rgba(90,60,20,.12)); }
.basket .f1 { left:4%; top:30%; } .basket .f2 { left:26%; top:2%; animation-delay:-1.2s; }
.basket .f3 { left:50%; top:34%; animation-delay:-2.1s; } .basket .f4 { left:72%; top:8%; animation-delay:-.6s; }
.basket .f5 { left:30%; top:58%; animation-delay:-3s; }
.basket-shadow { position:absolute; left:10%; right:6%; bottom:0; height:26px; border-radius:50%; background: radial-gradient(ellipse, rgba(110,80,40,.16), transparent 70%); }

/* tombol */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius:999px; border:1px solid var(--line); background:var(--paper); color:var(--ink); font-weight:500;
  transition: transform .1s, box-shadow .1s, background .15s; }
.stButton > button:hover { border-color:#cbbba3; color:var(--ink); background:#fff; }
.stButton > button[kind="primary"] {
  background:var(--ink); color:#fff8ec; border:0; box-shadow:0 3px 0 #000; font-weight:600; }
[data-testid="stFormSubmitButton"] > button, [data-testid="stFormSubmitButton"] > button:focus,
[data-testid="stFormSubmitButton"] > button:focus-visible, [data-testid="stFormSubmitButton"] > button:active {
  background:#f6e3c4 !important; color:#5a3d12 !important; border:1px solid #e6c995 !important;
  box-shadow:0 3px 0 #d8b57a !important; outline:none !important; min-width:120px; min-height:2.6rem; }
[data-testid="stFormSubmitButton"] > button:hover { background:#f9e9cf !important; border-color:#e6c995 !important; color:#5a3d12 !important;
  transform:translateY(-1px); box-shadow:0 4px 0 #d8b57a !important; }
[data-testid="stFormSubmitButton"] > button:active { transform:translateY(1px); box-shadow:0 1px 0 #d8b57a !important; }
[data-testid="stFormSubmitButton"] > button p { color:#5a3d12 !important; font-weight:600; }
.stButton > button[kind="primary"]:hover { background:var(--ink); color:#fff8ec; transform:translateY(-1px); box-shadow:0 4px 0 #000; }
.stButton > button[kind="primary"] p { color:#fff8ec; }

/* kotak upload */
[data-testid="stFileUploaderDropzone"] { background:#fbf7f0; border:2px dashed #dccbb2; border-radius:16px; padding: 2.2rem 1rem; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--good); background:#f6faf0; }
[data-testid="stFileUploaderDropzone"] button { border-radius:999px; }

/* kartu */
.card { background:var(--paper); border:1px solid var(--line); border-radius:20px; padding:22px 24px; margin-bottom:14px; }
.frame { background:var(--paper); padding:12px; border-radius:22px; border:1px solid var(--line); box-shadow:0 18px 40px -22px rgba(90,60,20,.35); transform: rotate(-1deg); position:relative; }
.frame img { width:100%; aspect-ratio:1; object-fit:cover; border-radius:14px; display:block; }
.stamp { position:absolute; top:26px; right:24px; font-family:var(--serif); font-weight:700; font-size:1.5rem; text-transform:uppercase; letter-spacing:.08em;
  padding:4px 14px; border:3px solid currentColor; border-radius:8px; transform:rotate(-10deg); background:rgba(255,253,248,.85); animation: stamp .45s cubic-bezier(.2,1.6,.4,1) both; }
.stamp.good { color:var(--good) !important; } .stamp.bad { color:var(--bad) !important; }
.tips { list-style:none; counter-reset:t; padding:0 !important; margin:14px 0 !important; display:grid; gap:10px; }
.tips li { margin:0 !important; counter-increment:t; display:flex; gap:12px; align-items:center; background:var(--paper); border:1px solid var(--line); padding:10px 14px; border-radius:12px; }
.tips li::before { content:counter(t); font-family:var(--serif); font-weight:700; width:28px; height:28px; flex:none; display:grid; place-items:center; border-radius:50%; background:#f6d79c; }

.result { background:var(--paper); border:1px solid var(--line); border-radius:20px; padding:22px 24px; position:relative; overflow:hidden; animation: rise .45s both; }
.result::before { content:""; position:absolute; left:0; right:0; top:0; height:6px; background:var(--fruit); }
.result-top { display:grid; grid-template-columns:auto 1fr auto; gap:14px; align-items:center; }
.r-icon { width:72px; height:72px; border-radius:50%; display:grid; place-items:center; background: color-mix(in srgb, var(--fruit) 16%, #fff); }
.r-icon svg { animation: wiggle .6s .2s; }
.r-name { margin:0 !important; font-size:.85rem !important; text-transform:uppercase; letter-spacing:.1em; color:var(--soft) !important; font-weight:600; }
.r-verdict { margin:0 !important; font-family:var(--serif); font-size:2rem !important; font-weight:700; line-height:1.1; }
.r-verdict.good { color:var(--good) !important; } .r-verdict.bad { color:var(--bad) !important; }
.r-verdict.ragu { color:var(--sun) !important; }
.r-sub { margin:4px 0 0 !important; color:var(--soft) !important; font-size:.92rem !important; }
.cmp-k.ragu { color:var(--sun) !important; }
.pct-hide { background:var(--sun-bg); color:#7a5410 !important; border-radius:12px; padding:10px 14px; font-size:.88rem !important; margin:6px 0 0 !important; }
.mini-stamp.ragu { color:var(--sun) !important; }
.ring { position:relative; width:74px; height:74px; }
.ring svg { width:100%; height:100%; transform:rotate(-90deg); }
.ring circle { fill:none; stroke-width:6; }
.ring .track { stroke:#efe6d8; }
.ring .val { stroke:var(--good); stroke-linecap:round; stroke-dasharray:169.6; animation: ring 1s cubic-bezier(.2,.8,.2,1) both; }
.ring .val.low { stroke:var(--sun); }
.ring span { position:absolute; inset:0; display:grid; place-items:center; font-weight:700; font-size:.95rem; }
.r-sentence { margin:16px 0 0; color:#4d443b !important; }
.warn { background:var(--sun-bg); color:#7a5410 !important; padding:10px 14px; border-radius:12px; font-size:.92rem; margin:14px 0 0; }
.versus { margin-top:16px; border:1px dashed var(--line); border-radius:12px; overflow:hidden; }
.versus div { display:grid; grid-template-columns:100px 1fr auto; gap:10px; padding:8px 14px; font-size:.92rem; align-items:center; }
.versus div + div { border-top:1px dashed var(--line); }
.versus span { color:var(--soft) !important; font-size:.85rem; }
.versus i { font-style:normal; font-size:.78rem; font-weight:700; padding:2px 9px; border-radius:999px; }
.versus i.ok { background:var(--good-bg); color:var(--good) !important; } .versus i.miss { background:var(--bad-bg); color:var(--bad) !important; }
.sec { font-size:.78rem !important; text-transform:uppercase; letter-spacing:.08em; color:var(--soft) !important; margin:20px 0 10px; font-weight:600; }
.bars { list-style:none; margin:0; padding:0; display:grid; gap:9px; }
.bars li { display:grid; grid-template-columns:150px 1fr 44px; gap:10px; align-items:center; font-size:.9rem; }
.bars .bar { height:10px; background:#f1e9dc; border-radius:999px; overflow:hidden; }
.bars .bar i { display:block; height:100%; background:#d8c7ad; border-radius:999px; animation: grow .8s cubic-bezier(.2,.8,.2,1) both; }
.bars li:first-child .bar i { background:var(--fruit); }
.bars em { font-style:normal; color:var(--soft) !important; text-align:right; }
.saved { font-size:.85rem !important; color:var(--soft) !important; margin: 8px 0 0; }

.guess { background:var(--paper); border:1px solid var(--line); border-radius:20px; padding:24px 24px 8px; animation: rise .35s both; }
.guess h2 { font-size:1.5rem !important; margin: 0 0 6px; padding: 0; }
.score { display:flex; align-items:center; gap:22px; background:var(--ink); padding:12px 22px; border-radius:16px; margin:4px 0 16px; flex-wrap:wrap; }
.score * { color:#fff8ec !important; }
.score b { font-family:var(--serif); font-size:1.7rem; margin-right:8px; }
.score span { font-size:.85rem; opacity:.8; } .score .vs { font-family:var(--serif); font-style:italic; opacity:.6; } .score .of { margin-left:auto; }

/* foto contoh dan polaroid */
.st-key-samples [data-testid="stColumn"] img, .sample-img { border-radius:8px; }
.sample { background:#fff; padding:5px; border-radius:10px; box-shadow:0 4px 12px -4px rgba(90,60,20,.3); transform: rotate(var(--r)); transition: transform .15s; }
.sample:hover { transform: rotate(0) translateY(-3px) scale(1.04); }
.sample img { width:100%; aspect-ratio:1; object-fit:cover; display:block; border-radius:6px; }
.sample.picked { outline:3px solid var(--ink); outline-offset:2px; }
.st-key-samples .stButton > button { padding: 0 .5rem; min-height: 1.9rem; font-size:.82rem; margin-top: 4px; }

.polaroids { display:grid; grid-template-columns:repeat(auto-fill, minmax(118px, 1fr)); gap:22px 16px; padding-top:8px; }
.polaroid { position:relative; background:#fff; padding:7px 7px 9px; box-shadow:0 8px 18px -10px rgba(80,55,20,.45); border-radius:3px; transform: rotate(var(--r)); transition: transform .18s; }
.polaroid:hover { transform: rotate(0) translateY(-4px); }
.polaroid::before { content:""; position:absolute; top:-8px; left:50%; width:44px; height:15px; margin-left:-22px; background: color-mix(in srgb, var(--tape) 55%, transparent); transform:rotate(-4deg); }
.polaroid img { width:100%; aspect-ratio:1; object-fit:cover; display:block; }
.cap { display:block; margin-top:7px; font-family:var(--serif); font-weight:600; font-size:.88rem; }
.polaroid small { display:block; color:var(--soft) !important; font-size:.7rem; margin-top:2px; line-height:1.35; }
.mini-stamp { position:absolute; top:14px; right:12px; background:rgba(255,253,248,.9); font-style:normal; font-size:.66rem; text-transform:uppercase; letter-spacing:.08em; font-weight:700; border:1.5px solid currentColor; border-radius:4px; padding:0 5px; transform:rotate(-6deg); }
.mini-stamp.good { color:var(--good) !important; } .mini-stamp.bad { color:var(--bad) !important; }
[class*="st-key-gallery"] .stButton > button { padding: 0 .4rem; min-height: 1.7rem; font-size:.78rem; border:0; background:transparent; color:var(--soft); text-decoration: underline; text-underline-offset:3px; }

.fstat { background:var(--paper); border:1px solid var(--line); border-radius:18px; padding:16px; position:relative; }
.fstat svg { position:absolute; right:12px; top:12px; }
.fstat .fname { font-size:.85rem; color:var(--soft) !important; }
.fstat .fnum { display:block; font-family:var(--serif); font-size:2.2rem; font-weight:700; line-height:1.1; }
.fsplit { display:flex; height:6px; border-radius:999px; overflow:hidden; margin:6px 0 4px; background:#eee; }
.fsplit i.good { background:var(--good); } .fsplit i.bad { background:var(--bad); }
.fstat small { color:var(--soft) !important; font-size:.78rem; }

.model { border:1px solid var(--line); border-radius:16px; padding:18px 20px; background:#fff; }
.model.active { border-color:#b9d6ad; background:#fafdf6; }
.model-head { display:flex; justify-content:space-between; align-items:center; }
.model h4 { margin:0; font-size:1.05rem; }
.tag { font-size:.78rem; color:var(--good) !important; background:var(--good-bg); padding:2px 10px; border-radius:999px; }
.big { font-family:var(--serif); font-size:2.2rem !important; margin:8px 0 6px; }
.big small { font-family:inherit; font-size:.9rem; color:var(--soft) !important; }
.meta { display:grid; grid-template-columns:130px 1fr; gap:6px 12px; font-size:.9rem; margin:0; }
.meta dt { color:var(--soft) !important; } .meta dd { margin:0; }
.mistakes { list-style:none; padding:0; margin:10px 0 0; }
.mistakes li { display:grid; grid-template-columns:1fr auto 1fr auto; gap:10px; align-items:center; padding:9px 0; border-bottom:1px dashed var(--line); font-size:.9rem; }
.mistakes .arrow { color:var(--soft) !important; font-size:.78rem; }
/* kebun + footer selebar layar, menempel di dasar halaman */
.kaki { margin:32px calc(50% - 50vw) 0; line-height:normal; }
.foot { background:#d2deb4; padding:6px 0 26px; color:#56603f !important; font-size:.82rem; }
.foot-in { max-width:clamp(1140px, 80vw, 1500px); margin:0 auto; padding:0 5rem; display:flex; gap:14px; align-items:center; justify-content:center; text-align:center; flex-wrap:wrap; }
@media (max-width: 735px) { .foot-in { padding:0 1rem; } }
[data-testid="stMain"] { overflow-x:hidden; }
.block-container { padding-bottom:0 !important; }
/* footer selalu di dasar layar, jadi waktu pindah halaman (isi lama dihapus sebelum isi baru datang) footernya nggak loncat ke atas */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { min-height: calc(100vh - 1.2rem); }
[data-testid="stElementContainer"]:has(.kaki) { margin-top: auto; }
/* elemen lama yang sedang diganti tetap tampil penuh (tanpa pudar) sampai isi baru datang */
[data-stale="true"] { opacity: 1 !important; transition: none !important; }

@keyframes bob { 0%,100% { translate:0 0; } 50% { translate:0 -12px; } }
@keyframes wiggle { 0%,100% { rotate:0deg; } 25% { rotate:-12deg; } 60% { rotate:9deg; } }
@keyframes stamp { from { opacity:0; transform:rotate(-30deg) scale(2.2); } to { opacity:1; transform:rotate(-10deg) scale(1); } }
@keyframes rise { from { opacity:0; transform:translateY(14px); } to { opacity:1; transform:none; } }
@keyframes ring { from { stroke-dashoffset:169.6; } }
@keyframes grow { from { width:0; } }
/* ===== v2: keranjang lebih hidup ===== */
.basket { height:330px; }
.basket .float { z-index:2; cursor:pointer; transition: scale .2s; }
.basket .float svg { display:block; transform-origin:50% 85%; }
.basket .float:hover { scale:1.12; }
.basket .float:hover svg { animation: wiggle .7s ease-in-out; }
.basket .f1 { left:2%; top:28%; } .basket .f2 { left:25%; top:0%; }
.basket .f3 { left:50%; top:32%; } .basket .f4 { left:73%; top:4%; }
.basket .f5 { left:28%; top:50%; }
.blob { position:absolute; border-radius:50%; filter: blur(2px); z-index:0; animation: morph 14s ease-in-out infinite; }
.blob.b1 { width:230px; height:210px; left:8%; top:8%; background: radial-gradient(circle at 40% 40%, #fbd9c4, #fbd9c400 70%); }
.blob.b2 { width:210px; height:200px; left:48%; top:-2%; background: radial-gradient(circle at 50% 50%, #f9e7a8, #f9e7a800 70%); animation-delay:-5s; }
.blob.b3 { width:240px; height:200px; left:34%; top:40%; background: radial-gradient(circle at 50% 50%, #dcebc0, #dcebc000 70%); animation-delay:-9s; }
.leaf { position:absolute; z-index:1; opacity:.9; animation: drift 9s ease-in-out infinite; pointer-events:none; }
.leaf.l0 { left:20%; top:20%; } .leaf.l1 { left:67%; top:58%; animation-delay:-2s; animation-duration:11s; }
.leaf.l2 { left:88%; top:30%; animation-delay:-4s; } .leaf.l3 { left:8%; top:72%; animation-delay:-6s; animation-duration:12s; }
.leaf.l4 { left:52%; top:6%; animation-delay:-3s; animation-duration:10s; }
.dot { position:absolute; width:8px; height:8px; border-radius:50%; z-index:1; animation: twinkle 3s ease-in-out infinite; }
.dot.d0 { left:16%; top:10%; background:#e8a33a; } .dot.d1 { left:46%; top:24%; background:#d8473b; animation-delay:-.8s; width:6px; height:6px; }
.dot.d2 { left:92%; top:12%; background:#86ad3f; animation-delay:-1.4s; } .dot.d3 { left:70%; top:82%; background:#ee8420; animation-delay:-2s; width:6px; height:6px; }
.dot.d4 { left:4%; top:52%; background:#6fa834; animation-delay:-.4s; width:5px; height:5px; } .dot.d5 { left:60%; top:50%; background:#e2b021; animation-delay:-2.4s; }
.hero-chips { display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; }
.chip-f { display:inline-flex; align-items:center; gap:6px; padding:4px 12px 4px 6px; border-radius:999px; font-size:.86rem;
  background: color-mix(in srgb, var(--fruit) 14%, #fffdf8); border:1px solid color-mix(in srgb, var(--fruit) 30%, transparent); }
@keyframes morph { 0%,100% { border-radius:50% 46% 54% 50%; transform:translate(0,0) scale(1); } 33% { border-radius:42% 58% 46% 54%; transform:translate(10px,-8px) scale(1.06); } 66% { border-radius:56% 44% 52% 48%; transform:translate(-8px,6px) scale(.96); } }
@keyframes drift { 0%,100% { transform: translate(0,0) rotate(0deg); } 25% { transform: translate(14px,-10px) rotate(25deg); } 50% { transform: translate(4px,-22px) rotate(-10deg); } 75% { transform: translate(-12px,-8px) rotate(18deg); } }
@keyframes twinkle { 0%,100% { opacity:.25; transform:scale(.7); } 50% { opacity:1; transform:scale(1.15); } }

/* ===== v2: kotak upload ===== */
.st-key-uploadbox { background:var(--paper); border:1px solid var(--line); border-radius:24px; padding:22px 22px 14px; box-shadow:0 18px 40px -26px rgba(90,60,20,.35); }
.up-head { text-align:center; }
.up-icons { display:flex; justify-content:center; gap:4px; margin-bottom:6px; }
.up-icons svg { animation: bob 3.2s ease-in-out infinite; }
.up-icons svg:nth-child(2) { animation-delay:-.6s; } .up-icons svg:nth-child(3) { animation-delay:-1.2s; }
.up-icons svg:nth-child(4) { animation-delay:-1.8s; } .up-icons svg:nth-child(5) { animation-delay:-2.4s; }
.up-title { font-family:var(--serif); font-weight:700; font-size:1.45rem !important; margin:0 !important; }
.up-sub { color:var(--soft) !important; font-size:.9rem !important; margin:2px 0 4px !important; }
.st-key-uploadbox [data-testid="stElementContainer"]:has([data-testid="stButtonGroup"]) { width:100% !important; display:flex; justify-content:center; }
.st-key-uploadbox [data-testid="stButtonGroup"] { display:flex; width:auto !important; justify-content:center; margin:6px 0 4px; }
.st-key-uploadbox [data-testid="stButtonGroup"] [role="radiogroup"] { display:flex; justify-content:center; gap:8px; width:100%; }
.st-key-uploadbox [data-testid="stButtonGroup"] button { border-radius:999px !important; padding:4px 18px; border:1px solid var(--line) !important; background:#f5ede1 !important; flex:0 0 auto; }
.st-key-uploadbox [data-testid="stButtonGroup"] button[aria-checked="true"] { background:var(--ink) !important; border-color:var(--ink) !important; }
.st-key-uploadbox [data-testid="stButtonGroup"] button[aria-checked="true"] p { color:#fff8ec !important; }
.st-key-uploadbox [data-testid="stFileUploaderDropzone"] { min-height:200px; padding:3rem 1rem; align-items:center; }
/* kotak upload langsung tampil mendatar (tanpa sempat tersusun ke bawah dulu waktu halaman dibuka) */
.st-key-uploadbox [data-testid="stFileUploaderDropzone"] { flex-direction:row !important; justify-content:center !important; gap:1rem; }
.st-key-uploadbox [data-testid="stFileUploaderDropzone"] > span { margin:0 !important; }
.st-key-uploadbox [data-testid="stFileUploaderDropzoneInstructions"] { display:flex !important; margin:0 !important; text-align:left; flex:0 1 auto !important; min-width:0; }

/* ===== v2: animasi pemindai ===== */
.scan { position:absolute; inset:12px; border-radius:14px; overflow:hidden; pointer-events:none; }
.scan::before { content:""; position:absolute; inset:0; background: rgba(255,248,236,.18); }
.scan i { position:absolute; left:0; right:0; height:70px; top:-70px;
  background: linear-gradient(180deg, rgba(232,163,58,0), rgba(232,163,58,.35) 80%, #e8a33a 100%); animation: scan 1.1s ease-in-out infinite alternate; }
.scan span { position:absolute; left:50%; bottom:14px; transform:translateX(-50%); background:rgba(44,38,32,.82); color:#fff8ec !important;
  padding:5px 14px; border-radius:999px; font-size:.85rem; white-space:nowrap; }
@keyframes scan { from { top:-70px; } to { top:calc(100% - 4px); } }
.stamp { animation-delay:.1s; }

/* ===== v2: warna hasil mengikuti buah & kondisi ===== */
.result.good { --tint: var(--fruit); background: color-mix(in srgb, var(--fruit) 9%, #fffdf8); border-color: color-mix(in srgb, var(--fruit) 30%, var(--line)); }
.result.bad  { --tint: color-mix(in srgb, var(--fruit) 45%, #8b7355); background: color-mix(in srgb, #8b7355 9%, #fffdf8); border-color: color-mix(in srgb, #8b7355 28%, var(--line)); }
.result::before { background: var(--tint, var(--fruit)); height:8px; }
.result .bars i { background: var(--tint, var(--fruit)) !important; }
.result.bad .r-icon { filter: saturate(.55) brightness(.92); }
.frame.tinted { background: color-mix(in srgb, var(--fruit) 12%, #fffdf8); border-color: color-mix(in srgb, var(--fruit) 30%, var(--line)); }

/* ===== v2: foto contoh lebih besar ===== */
.st-key-samples .sample { padding:7px; border-radius:14px; box-shadow:0 8px 18px -8px rgba(90,60,20,.35); transition: transform .2s, box-shadow .2s; margin-top:8px; }
.st-key-samples .sample:hover { transform: rotate(0) translateY(-8px) scale(1.03); box-shadow:0 18px 28px -12px rgba(90,60,20,.45); }
.st-key-samples .sample img { border-radius:9px; }
.st-key-samples .stButton > button { margin-top:4px; }

/* ===== v2: riwayat ===== */
.chart-card { background:var(--paper); border:1px solid var(--line); border-radius:20px; padding:20px 22px; }
.chart-head { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:10px; }
.chart-head .sec { margin:0 !important; }
.legend { display:flex; gap:14px; flex-wrap:wrap; font-size:.85rem; color:var(--soft); }
.legend span { display:inline-flex; align-items:center; gap:6px; color:var(--soft) !important; }
.legend i { width:12px; height:12px; border-radius:3px; display:inline-block; }
.riwayat-chart { display:grid; grid-template-columns: 240px 1fr; gap:28px; align-items:center; margin-top:8px; }
.donut { --p:50; width:170px; height:170px; border-radius:50%; margin:0 auto; display:grid; place-items:center;
  background: conic-gradient(var(--a) 0 calc(var(--p) * 1%), #fffdf8 0 calc(var(--p) * 1% + .6%), var(--b) 0 99.4%, #fffdf8 0); animation: rise .5s both; }
.donut > div { width:118px; height:118px; border-radius:50%; background:var(--paper); display:grid; place-content:center; text-align:center; }
.donut b { font-family:var(--serif); font-size:2rem; line-height:1; } .donut span { font-size:.8rem; color:var(--soft) !important; }
.donut-cap { display:flex; justify-content:center; gap:16px; margin-top:12px; font-size:.9rem; }
.donut-cap p { margin:0 !important; display:flex; align-items:center; gap:6px; }
.donut-cap i { width:12px; height:12px; border-radius:3px; display:inline-block; }
.hbars { list-style:none; padding:0 !important; margin:0 !important; display:grid; gap:10px; }
.hbars li { display:grid; grid-template-columns: 120px 1fr 36px; align-items:center; gap:12px; margin:0 !important; }
.hb-name { display:flex; align-items:center; gap:8px; font-weight:500; }
.hb-track { display:flex; gap:2px; height:26px; background:#f5ede1; border-radius:6px; overflow:hidden; }
.hb-track .seg { display:flex; align-items:center; justify-content:flex-end; padding-right:7px; min-width:22px; animation: grow .7s cubic-bezier(.2,.8,.2,1) both; }
.hb-track .seg:last-child { border-radius:0 4px 4px 0; }
.hb-track em { font-style:normal; font-size:.78rem; font-weight:600; color:#fff !important; }
.hb-track em.dark { color:#3a2414 !important; }
.hb-total { font-family:var(--serif); font-weight:700; text-align:right; }
[class*="st-key-gallery"] .polaroid { padding:10px 10px 12px; }
[class*="st-key-gallery"] .polaroid b { font-size:1rem; }
[class*="st-key-gallery"] .polaroid small { font-size:.78rem; }

/* ===== v2: tentang model ===== */
.gbars { display:grid; gap:16px; container-type:inline-size; }
.hero-data { font-size:.86rem !important; color:var(--soft) !important; margin:4px 0 14px !important; max-width:34rem; }
.gb-title { font-size:.8rem !important; text-transform:uppercase; letter-spacing:.1em; color:var(--soft) !important; margin:0 0 6px !important; }
.gb-row { display:grid; grid-template-columns: 110px 1fr 72px; gap:10px; align-items:center; margin-bottom:6px; }
.gb-lab { font-size:.88rem; }
.gb-track { height:22px; background:#f5ede1; border-radius:6px; position:relative; }
.gb-track i { display:block; height:100%; border-radius:0 4px 4px 0; animation: grow .9s cubic-bezier(.2,.8,.2,1) both; }
.gb-row b { font-family:var(--serif); text-align:right; }
.gbars.small .gb-track { height:14px; } .gbars.small .gb-row { margin-bottom:4px; } .gbars.small { gap:12px; }
.gb-axis { margin-left:120px; margin-right:82px; position:relative; height:18px; border-top:1px solid var(--line); }
.gb-axis > div { position:relative; height:100%; }
.gb-axis span { position:absolute; top:2px; transform:translateX(-50%); font-size:.75rem; color:var(--soft) !important; }
.err-grid { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:18px; margin-top:6px; }
.err-card { background:var(--paper); border:1px solid var(--line); border-radius:18px; padding:14px; }
.err-pics { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
.err-pics figure { margin:0; }
.err-pics img { width:100%; aspect-ratio:1; object-fit:cover; border-radius:10px; display:block; }
.err-pics figcaption { font-size:.68rem; color:var(--soft) !important; text-transform:uppercase; letter-spacing:.06em; margin-top:4px; }
.err-rows { margin-top:10px; }
.err-rows p { display:grid; grid-template-columns:62px 1fr auto; gap:8px; align-items:baseline; margin:0 !important; padding:5px 0; border-bottom:1px dashed var(--line); font-size:.88rem; }
.err-rows span { color:var(--soft) !important; font-size:.78rem; }
.err-rows b.miss { color:var(--bad) !important; }
.err-rows em { font-style:normal; font-weight:600; font-size:.85rem; }
.err-chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
.err-chip { font-size:.72rem; padding:2px 9px; border-radius:999px; background:var(--bad-bg); color:var(--bad) !important; }
.err-chip.ragu { background:var(--sun-bg); color:var(--sun) !important; }
.err-note { font-size:.82rem !important; color:var(--soft) !important; margin:8px 0 0 !important; line-height:1.45; }
@media (max-width: 900px) { .err-grid { grid-template-columns:repeat(2, minmax(0, 1fr)); } }
@media (max-width: 560px) { .err-grid { grid-template-columns:1fr; } }
/* ===== buah bermuka ===== */
.face .eye { transform-box:fill-box; transform-origin:center; animation: kedip 5.2s infinite; }
.basket .f2 .face .eye { animation-delay:-1.4s; } .basket .f3 .face .eye { animation-delay:-2.7s; }
.basket .f4 .face .eye { animation-delay:-3.9s; } .basket .f5 .face .eye { animation-delay:-.8s; }
@keyframes kedip { 0%, 93%, 100% { transform:scaleY(1); } 95.5% { transform:scaleY(.1); } }
.r-icon { position:relative; overflow:hidden; }
.r-icon .fruit-ico { position:relative; z-index:1; }
.r-icon .f-banana { translate:4px 1px; }   /* bentuk pisang condong ke kiri, geser supaya tampak di tengah lingkaran */
.lalat { z-index:2; }
.result .balon { margin:16px 0 0 !important; }
.result .r-sentence { margin:14px 0 0 !important; }
.result .sec { margin:20px 0 10px !important; }
.result .saved { margin:14px 0 0 !important; }
.lalat { position:absolute; left:50%; top:50%; width:14px; height:10px; margin:-5px 0 0 -7px; animation: lalat 3.2s linear infinite; pointer-events:none; }
.lalat svg { display:block; animation: kepak .12s linear infinite alternate; }
@keyframes lalat { 0% { transform:rotate(0deg) translateX(30px) rotate(0deg); } 100% { transform:rotate(360deg) translateX(30px) rotate(-360deg); } }
@keyframes kepak { from { transform:translateY(0); } to { transform:translateY(-1.5px); } }
.result.bad .r-icon { filter: saturate(.72); }
.balon { position:relative; margin:14px 0 0; background:#fff; border:1.5px solid color-mix(in srgb, var(--fruit) 45%, var(--line)); border-radius:16px; padding:10px 14px; }
.balon::before { content:""; position:absolute; top:-9px; left:26px; width:14px; height:14px; background:#fff;
  border-left:1.5px solid color-mix(in srgb, var(--fruit) 45%, var(--line)); border-top:1.5px solid color-mix(in srgb, var(--fruit) 45%, var(--line)); transform:rotate(45deg); }
.balon.ragu, .balon.ragu::before { background:var(--sun-bg); border-color:#e9c98a; }
.balon p { margin:0 !important; font-size:.95rem; color:var(--ink) !important; }
.scan span { display:inline-flex; align-items:center; gap:7px; padding-left:8px; }
.scan span svg { animation: gemetar .18s linear infinite alternate; }
@keyframes gemetar { from { transform:translateX(-1px) rotate(-3deg); } to { transform:translateX(1px) rotate(3deg); } }
/* ranting di pojok atas, hanya di layar lebar */
[data-testid="stElementContainer"]:has(.ranting) { height:0; margin-bottom:-1rem; overflow:visible; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(> iframe), [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(iframe[height="0"]) { height:0; margin-bottom:-1rem; overflow:hidden; }
.ranting { display:none; position:fixed; top:0; width:min(300px, calc((100vw - clamp(1140px, 80vw, 1500px)) / 2 + 40px)); z-index:1; pointer-events:none; line-height:0; }
.ranting.kiri { left:0; }
.ranting.kanan { right:0; transform:scaleX(-1); }
.ranting svg { width:100%; height:auto; overflow:visible; }
/* goyangan dipasang di <svg> (bukan di dalamnya) supaya dikerjakan kartu grafis, tidak membebani browser */
.ranting svg { transform-origin:0 0; animation:ayun 7s ease-in-out infinite alternate; will-change:transform; }
.ranting.kanan svg { animation-delay:-3.5s; }
@keyframes ayun { from { transform:rotate(-1.8deg); } to { transform:rotate(1.8deg); } }
@media (min-width: 1360px) { .ranting { display:block; } }
@media (prefers-reduced-motion: reduce) { .ranting svg { animation:none; } }
/* animasi yang sedang tidak terlihat di layar dihentikan sementara (diatur skrip di bawah) */
.diam, .diam * { animation-play-state:paused !important; }
/* kebun kecil di bawah halaman Cek foto */
.kebun { line-height:0; }
.kebun svg { width:100%; height:170px; display:block; overflow:visible; }
.kebun.datar svg { height:56px; }
@media (max-width: 640px) { .kebun svg { height:120px; } .kebun.datar svg { height:44px; } }
.kebun .pohon { transform-box:fill-box; transform-origin:50% 100%; animation:goyang 5.5s ease-in-out infinite alternate; }
@keyframes goyang { from { transform:rotate(-1.6deg); } to { transform:rotate(1.6deg); } }
.kebun .gugur { transform-box:fill-box; transform-origin:center; opacity:0; animation:gugur 11s ease-in infinite; }
.kebun .gugur.g1 { animation-delay:-5.5s; animation-duration:13s; }
@keyframes gugur {
  0%, 55% { opacity:0; transform:translate(0,0) rotate(0); }
  60% { opacity:1; }
  80% { transform:translate(-18px,46px) rotate(140deg); opacity:1; }
  92%, 100% { transform:translate(-8px,82px) rotate(250deg); opacity:0; }
}
@media (prefers-reduced-motion: reduce) { .face .eye, .lalat, .lalat svg, .scan span svg { animation:none; } }
@media (prefers-reduced-motion: reduce) { .kebun .pohon, .kebun .gugur { animation:none; } }
.note { font-size:.85rem !important; color:var(--soft) !important; margin:12px 0 0 !important; }
.svgchart { width:100%; height:auto; display:block; margin-top:6px; }
.svgchart .grid { stroke:#ebe0cf; stroke-width:1; }
.svgchart .tick, .svgchart .xs { font-size:11px; fill:#8a7d6e; }
.svgchart .xl { font-size:12px; fill:#2c2620; }
.svgchart .endlab { font-size:12px; fill:#2c2620; font-weight:600; }
.svgchart .hit:hover { fill:rgba(44,38,32,.12); }
.svgchart path:hover, .svgchart rect:hover { opacity:.8; }
@media (max-width: 900px) { .riwayat-chart { grid-template-columns:1fr; } .basket { height:220px; } }

/* jarak kartu hasil ke tombol, dan tautan berbentuk tombol */
.st-key-aksi { margin-top:18px; }
[class*="st-key-linkbtn"] a { display:flex !important; justify-content:center; align-items:center; min-height:2.6rem; padding:.45rem 1.2rem !important;
  border-radius:999px !important; background:#f6e3c4 !important; border:1px solid #e6c995 !important; box-shadow:0 3px 0 #d8b57a;
  text-decoration:none !important; transition: transform .1s, box-shadow .1s, background .15s; }
[class*="st-key-linkbtn"] a:hover { background:#f9e9cf !important; transform:translateY(-1px); box-shadow:0 4px 0 #d8b57a; }
[class*="st-key-linkbtn"] a p, [class*="st-key-linkbtn"] a span { color:#5a3d12 !important; font-weight:600; }
.st-key-linkbtn_kosong, .st-key-goldbtn_kosong { width:fit-content; }
.empty-filter { background:var(--paper); border:1px dashed #dccbb2; border-radius:16px; padding:22px; text-align:center; color:var(--soft) !important; margin-top:18px; }
[class*="st-key-goldbtn_"] .stButton > button { min-height:2.6rem; background:#f6e3c4 !important; border:1px solid #e6c995 !important; box-shadow:0 3px 0 #d8b57a; }
[class*="st-key-goldbtn_"] .stButton > button:hover { background:#f9e9cf !important; transform:translateY(-1px); box-shadow:0 4px 0 #d8b57a; }
[class*="st-key-goldbtn_"] .stButton > button p { color:#5a3d12 !important; font-weight:600; }
/* filter riwayat: Kondisi rata kanan dengan kartu grafik di atasnya */
.st-key-filterbar [data-testid="stColumn"]:last-child [data-testid="stElementContainer"] { width:100% !important; display:flex; justify-content:flex-end; }
.st-key-filterbar [data-testid="stColumn"]:last-child [data-testid="stButtonGroup"] { width:auto !important; display:flex; flex-direction:column; align-items:flex-start; }
@media (max-width: 640px) { .st-key-filterbar [data-testid="stColumn"]:last-child [data-testid="stElementContainer"] { justify-content:flex-start; } }
/* ===== bandingkan 2 model ===== */
.st-key-cmpbtn { margin-top:10px; }
.st-key-cmpbtn .stButton > button { min-height:2.6rem; background:transparent !important; border:1.5px dashed #cdb48c !important; color:#5a3d12; }
.st-key-cmpbtn .stButton > button:hover { background:#fbf1e0 !important; border-style:solid !important; }
.st-key-cmpbtn .stButton > button p { color:#5a3d12 !important; font-weight:600; }
.st-key-banding { animation: rise .4s both; }
.cmp-banner { border-radius:14px; padding:12px 16px; margin:10px 0 16px; font-size:.98rem; }
.cmp-banner.ok { background:#e7f1df; border:1px solid #c9dfb8; } .cmp-banner.beda { background:#fbe7da; border:1px solid #efc6ab; }
.cmp-grid { display:grid; grid-template-columns:1fr 1fr; gap:22px; }
.cmp-col { background:var(--paper); border:1px solid var(--line); border-radius:20px; padding:16px 18px 18px; position:relative; overflow:hidden; }
.cmp-col::before { content:""; position:absolute; left:0; right:0; top:0; height:6px; background:var(--model); }
.cmp-head { display:flex; justify-content:space-between; align-items:center; margin:4px 0 12px; }
.cmp-head b { font-family:var(--serif); font-size:1.2rem; color:var(--model) !important; }
.cmp-head span { font-size:.78rem; padding:2px 10px; border-radius:999px; background: color-mix(in srgb, var(--model) 12%, #fffdf8); color: var(--model) !important; }
.cmp-img img { width:100%; aspect-ratio:1; object-fit:cover; border-radius:12px; display:block; }
.cmp-verdict { display:grid; grid-template-columns:auto 1fr auto; gap:10px; align-items:center; margin:14px 0 10px; }
.cmp-verdict .r-name { margin:0 !important; font-size:.75rem !important; }
.cmp-k { font-family:var(--serif); font-weight:700; font-size:1.35rem !important; margin:0 !important; line-height:1.1; }
.cmp-k.good { color:var(--good) !important; } .cmp-k.bad { color:var(--bad) !important; }
.cmp-conf { margin:0 !important; text-align:right; line-height:1.1; } .cmp-conf b { font-family:var(--serif); font-size:1.3rem; display:block; }
.cmp-conf span { font-size:.75rem; color:var(--soft) !important; }
.cmp-col .bars { padding:0 !important; margin:0 !important; }
@media (max-width: 900px) { .cmp-grid { grid-template-columns:1fr; } }
/* ===== 4 skenario ===== */
.cmp-grid.four { grid-template-columns: repeat(4, 1fr); gap:14px; }
.cmp-col.mini { padding:12px 12px 14px; }
.cmp-col.mini .cmp-head { margin:2px 0 0; } .cmp-col.mini .cmp-head b { font-size:1rem; }
.cmp-data { font-size:.78rem !important; margin:0 0 8px !important; font-weight:600; }
.cmp-data.aug { color:#00897b !important; } .cmp-data.ori { color:#b5651d !important; }
.cmp-col.mini .cmp-k { font-size:1.05rem !important; } .cmp-col.mini .cmp-conf b { font-size:1rem; }
.cmp-col.mini .cmp-verdict { gap:6px; margin:10px 0 0; }
.gb-row.wide { grid-template-columns: 210px 1fr 76px; }
.gb-axis.wide { margin-left:220px; margin-right:86px; }
/* kartu grafik sempit (split screen, HP): nama batang pindah ke atas batangnya supaya batang dan angka sumbu tidak terjepit */
@container (max-width: 400px) {
  .gb-row.wide { grid-template-columns: 1fr 72px; row-gap:2px; }
  .gb-row.wide .gb-lab { grid-column: 1 / -1; font-size:.82rem; }
  .gb-axis.wide { margin-left:0; margin-right:82px; }
}
@container (max-width: 300px) {
  .gb-row:not(.wide) { grid-template-columns: 1fr 64px; row-gap:2px; }
  .gb-row:not(.wide) .gb-lab { grid-column: 1 / -1; font-size:.82rem; }
  .gb-axis:not(.wide) { margin-left:0; margin-right:74px; }
}
@media (max-width: 1100px) { .cmp-grid.four { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 900px) { .hero h1 { font-size:2.2rem !important; } .basket { height:180px; } .basket svg { width:60px; height:60px; } }
.st-key-burger { display:none !important; }
.st-key-burger [data-testid="stPopover"] button { border-radius:999px; min-height:38px; background:#fffdf8; border:1px solid rgba(120,90,50,.18); }
[data-testid="stPopoverBody"] [class*="st-key-bnav_"] .stButton > button { border-radius:999px; min-height:40px; min-width:180px; justify-content:flex-start; border:none; background:transparent; }
[data-testid="stPopoverBody"] [class*="st-key-bnav_"] .stButton > button:hover { background:#f3eadb; }
[data-testid="stPopoverBody"] [class*="st-key-bnav_"][class*="_on"] .stButton > button { background:#2b241c; color:#fffaf0; }
[data-testid="stPopoverBody"] [class*="st-key-bnav_"][class*="_on"] .stButton > button p { color:#fffaf0; }
/* layar sempit (split screen / HP): menu tetap satu baris, buah melayang dibuat ringkas */
@media (max-width: 640px) {
  .st-key-navbar [data-testid="stColumn"] [data-testid="stHorizontalBlock"] { flex-direction:row !important; flex-wrap:nowrap !important; gap:.4rem !important; }
  .st-key-navbar [data-testid="stColumn"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { width:auto !important; min-width:0 !important; flex:1 1 0 !important; }
  .st-key-navbar > [data-testid="stHorizontalBlock"] { gap:.5rem !important; }
  [class*="st-key-nav_"] .stButton > button { min-height:36px; padding:0 .5rem; }
  [class*="st-key-nav_"] .stButton > button p { font-size:.85rem; white-space:nowrap; }
  .basket { height:150px; max-width:440px; margin:22px auto 44px; }
  .blob.b3 { top:12%; }
  .leaf.l0, .leaf.l4 { display:none; }
  .basket svg { width:54px; height:54px; }
  .blob { transform:scale(.7); }
  /* foto contoh dan galeri riwayat: tetap berjajar kecil, tidak satu foto selebar layar */
  .st-key-samples [data-testid="stHorizontalBlock"]:has(.sample),
  [class*="st-key-gallery_"] [data-testid="stHorizontalBlock"] { flex-direction:row !important; flex-wrap:wrap !important; gap:.8rem !important; }
  .st-key-samples [data-testid="stHorizontalBlock"]:has(.sample) > [data-testid="stColumn"],
  [class*="st-key-gallery_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { width:auto !important; min-width:0 !important; flex:0 1 calc((100% - 1.6rem) / 3) !important; }
  .st-key-samples .stButton > button p { font-size:.75rem; white-space:nowrap; }
  /* menu jadi burger di baris logo */
  .st-key-navbar [data-testid="stHorizontalBlock"]:has(.st-key-burger) { flex-direction:row !important; flex-wrap:nowrap !important; align-items:center; }
  .st-key-navbar [data-testid="stHorizontalBlock"]:has(.st-key-burger) > [data-testid="stColumn"]:first-child { flex:1 1 auto !important; width:auto !important; min-width:0 !important; }
  .st-key-navbar [data-testid="stHorizontalBlock"]:has(.st-key-burger) > [data-testid="stColumn"]:last-child { flex:0 0 auto !important; width:auto !important; min-width:0 !important; }
  .st-key-navmenu { display:none !important; }
  .st-key-burger { display:flex !important; justify-content:flex-end; }
  /* tombol Ganti contoh selebar tulisannya saja */
  .st-key-goldbtn_ganti .stButton > button, .st-key-goldbtn_terakhir .stButton > button,
  .st-key-goldbtn_semua .stButton > button { width:auto !important; min-width:160px; padding:0 1.8rem !important; }
  .st-key-goldbtn_semua .stButton { display:flex; justify-content:center; }
}
@media (min-width: 481px) and (max-width: 640px) {
  .st-key-samples [data-testid="stHorizontalBlock"]:has(.sample),
  [class*="st-key-gallery_"] [data-testid="stHorizontalBlock"] { gap:.6rem !important; }
  .st-key-samples [data-testid="stHorizontalBlock"]:has(.sample) > [data-testid="stColumn"],
  [class*="st-key-gallery_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex:1 1 0 !important; }
  .st-key-samples .stButton > button { padding:0 .2rem; }
  .polaroids { grid-template-columns:repeat(5, 1fr); }
}
/* HP: foto riwayat dan Barusan dicek sebesar foto contoh */
@media (max-width: 640px) {
  .polaroids { gap:18px .6rem; }
  .polaroid, [class*="st-key-gallery"] .polaroid { padding:5px 5px 7px; }
  .polaroid::before { width:30px; height:11px; margin-left:-15px; top:-6px; }
  .polaroid b, .polaroid .cap, [class*="st-key-gallery"] .polaroid b, [class*="st-key-gallery"] .polaroid .cap { font-size:.8rem; }
  .mini-stamp { top:9px; right:7px; padding:0 3px; letter-spacing:.04em; }
  .polaroid small, [class*="st-key-gallery"] .polaroid small { font-size:.62rem; }
  .polaroid .mini-stamp { font-size:.5rem; }
  [class*="st-key-gallery_"] .stButton > button { min-height:30px; padding:0 .2rem; }
  [class*="st-key-gallery_"] .stButton > button p { font-size:.72rem; }
}
@media (max-width: 480px) { .polaroids { grid-template-columns:repeat(3, 1fr); } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


esc = _html.escape


@st.cache_resource(show_spinner="Menyiapkan model…")
def get_model(name, ori=False):
    return load_model(name, ori)


@st.cache_resource(show_spinner=False)
def get_cek_buah():
    return _cek_buah()


BATAS_BUAH = (get_cek_buah() or {}).get("batas", 0.5)


def foto_bukan_buah(d):
    """Cek terpisah menilai foto ini bukan foto buah."""
    return d.get("skor_buah") is not None and d["skor_buah"] < BATAS_BUAH




def ss_default(**kw):
    for k, v in kw.items():
        st.session_state.setdefault(k, v)


ss_default(banding=None, sumber_foto="Upload foto", hasil_id=None, pending=None, tebakan=None, skor={"you": 0, "model": 0, "n": 0},
           contoh=None, upload_key=0, last_upload=None)


# ------------------------------------------------------------------ potongan HTML
def kartu_hasil(r, tebakan=None):
    baik = r["kondisi"] == "good"
    kalimat = ("Kulitnya kelihatan mulus, belum ada tanda busuk yang menonjol. Aman untuk dijual atau dimakan."
               if baik else "Ada bagian yang kelihatan busuk, memar, atau berjamur. Sebaiknya dipisahkan dari yang masih bagus.")
    off = 169.6 * (1 - (0 if r["ragu"] else r["keyakinan"]))
    vs = ""
    if r["asli"]:
        def row(k, v, ok=None):
            tag = "" if ok is None else f'<i class="{"ok" if ok else "miss"}">{"benar" if ok else "meleset"}</i>'
            return f"<div><span>{k}</span><b>{esc(v)}</b>{tag or '<i></i>'}</div>"
        vs = '<div class="versus">' + row("Label asli", r["asli"]["display_name"])
        vs += row("Model", f'{r["buah"]} - {"Baik" if baik else "Buruk"}', r["benar"])
        if tebakan:
            vs += row("Tebakanmu", "Masih bagus" if tebakan == "good" else "Sudah busuk", tebakan == r["asli"]["quality"])
        vs += "</div>"
    bars = "".join(
        f'<li><span>{esc(t["label"])}</span><div class="bar"><i style="width:{t["p"] * 100:.1f}%"></i></div>'
        f'<em>{"<1%" if t["p"] < 0.01 else pct(t["p"])}</em></li>' for t in r["top3"])
    muka = "bingung" if r["ragu"] else ("senang" if baik else "lemas")
    ragu = '<p class="warn">Model kurang yakin sama foto ini. Coba foto ulang dengan cahaya lebih terang dan buah di tengah.</p>' if r["ragu"] else ""
    if r["bukan_buah"]:   # cek terpisah menilai ini bukan foto buah: jangan sebut nama buah sama sekali
        judul_hasil = (f'<p class="r-name">Bukan foto buah</p><p class="r-verdict ragu">{JUDUL_BUKAN_BUAH}</p>'
                       f'<p class="r-sub">{SUB_BUKAN_BUAH}</p>')
    elif r["ragu"]:   # keyakinan di bawah batas: jangan tampilkan vonis bagus/busuk
        judul_hasil = (f'<p class="r-name">Paling mirip: {esc(r["buah"])}</p><p class="r-verdict ragu">{JUDUL_RAGU}</p>'
                       f'<p class="r-sub">{SUB_RAGU}</p>')
    else:
        judul_hasil = f'<p class="r-name">{esc(r["buah"])}</p><p class="r-verdict {r["kondisi"]}">{"Masih bagus" if baik else "Sudah busuk"}</p>'
    return f"""
<div class="result {'ragu' if r['ragu'] else r['kondisi']}" style="--fruit:{r['warna']}">
  <div class="result-top">
    <div class="r-icon">{ikon_muka(r['buah_key'], 60, muka)}{LALAT if muka == "lemas" else ""}</div>
    <div>{judul_hasil}</div>
    <div class="ring"><svg viewBox="0 0 64 64"><circle cx="32" cy="32" r="27" class="track"/>
      <circle cx="32" cy="32" r="27" class="val {'low' if r['ragu'] else ''}" style="stroke-dashoffset:{off:.1f}"/></svg>
      <span>{'?' if r['ragu'] else pct(r['keyakinan'])}</span></div>
  </div>
  {balon(r)}{f'<p class="r-sentence">{kalimat}</p>{ragu}' if KALIMAT_LAMA else ''}{vs}
  {f'<p class="sec">Peluang tiap kelas</p><p class="pct-hide">{CATATAN_FOTO_LAIN if r["bukan_buah"] else CATATAN_BUKAN_BUAH}</p>' if r['ragu'] else f'<p class="sec">Peluang tiap kelas</p><ul class="bars">{bars}</ul>'}
  <p class="saved">Tersimpan di riwayat · {esc(r['model'])}{f" · skor foto buah {r['skor_buah']:.2f}".replace(".", ",") if r.get('skor_buah') is not None else ""}</p>
</div>"""



# ------------------------------------------------------------------ bandingkan 2 model
def model_lain(nama):
    lain = [m for m in MODEL_NAMES if m != nama]
    return lain[0] if lain else None


@st.cache_data(show_spinner=False, max_entries=200)
def _prediksi_pembanding(img_bytes, model_name, ori=False):
    """Jalankan model pembanding pada foto riwayat. Tidak menyimpan entri riwayat baru."""
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    h = predict(get_model(model_name, ori), img)
    return {"label": h["label"]["label"], "confidence": h["confidence"], "top3": h["top3"],
            "cam": to_data_uri(overlay(img, h["cam"]))}


def pembanding(r, model=None, ori=False):
    m = model or model_lain(r["model"])
    if not m:
        return None
    d = dict(_prediksi_pembanding(r["img"], m, ori))
    d["model"], d["ori"] = m, ori
    return d


def panel_empat(r, hasil):
    """Empat skenario dalam satu baris: tiap model x (asli + augmentasi, asli saja)."""
    kartu = ""
    for h in hasil:
        lab = LABEL[h["label"]]
        k = lab["quality"]
        data = "asli saja" if h["ori"] else "asli + augmentasi"
        kartu += (f'<div class="cmp-col mini" style="--model:{C_MODEL.get(h["model"], "#888")};--fruit:{WARNA.get(lab["fruit"], "#7a7067")}">'
                  f'<div class="cmp-head"><b>{esc(h["model"])}</b></div><p class="cmp-data {"ori" if h["ori"] else "aug"}">{data}</p>'
                  f'<div class="cmp-img"><img src="{h["cam"]}" alt="Grad-CAM {esc(h["model"])} {data}"></div>'
                  f'<div class="cmp-verdict">{ikon(lab["fruit"], 26)}<div><p class="r-name">{esc(lab["fruit_id"])}</p>'
                  f'{vonis(k, h["confidence"], r["ragu"])}</div>'
                  + ('<p class="cmp-conf"><b>?</b></p></div></div>' if r["ragu"] else
                     f'<p class="cmp-conf"><b>{pct(h["confidence"], 1)}</b><span>yakin</span></p></div></div>'))
    label = {h["label"] for h in hasil}
    if r["ragu"]:
        pesan = ('<b>Hasil utama belum yakin.</b> Semua model tetap memilih salah satu dari 10 kelas, '
                 'jadi vonis dan persentasenya disembunyikan. Grad-CAM tetap ditampilkan untuk melihat bagian yang diperhatikan.')
    elif r["ragu"]:
        pesan = ('<b>Hasil utama belum yakin.</b> Lihat keyakinan tiap skenario. Kalau semuanya rendah, '
                 'kemungkinan foto ini bukan buah yang dikenal atau perlu difoto ulang.')
    elif len(label) == 1:
        lab = LABEL[hasil[0]["label"]]
        pesan = (f'<b>Keempat skenario sepakat:</b> {esc(lab["fruit_id"])}, '
                 f'{"masih bagus" if lab["quality"] == "good" else "sudah busuk"}. Bandingkan Grad-CAM-nya: '
                 'augmentasi bisa mengubah bagian buah yang diperhatikan model.')
    else:
        beda = [f'{esc(h["model"])} ({"asli saja" if h["ori"] else "asli + augmentasi"})' for h in hasil
                if h["label"] != r["pred_label"]]
        pesan = f'<b>Tidak semua sepakat.</b> Yang berbeda dari hasil utama: {", ".join(beda)}.'
    return (f'<div class="cmp"><div class="cmp-banner {"ok" if len(label) == 1 and not r["ragu"] else "beda"}">{pesan}</div>'
            f'<div class="cmp-grid four">{kartu}</div>'
            f'<p class="note">Satu foto belum cukup untuk menyimpulkan pengaruh augmentasi. Angka dari 1.624 foto test '
            f'ada di halaman Tentang model.</p></div>')


def vonis(k, conf, sembunyi=False):
    """Teks kondisi di kartu pembanding; di bawah batas kurang yakin (atau foto bukan buah) tidak ada vonis bagus/busuk."""
    if sembunyi or conf < settings()["ambang"]:
        return f'<p class="cmp-k ragu">{JUDUL_RAGU}</p>'
    return f'<p class="cmp-k {k}">{"Masih bagus" if k == "good" else "Sudah busuk"}</p>'


def kolom_model(nama, label, conf, top3, cam_src, utama, sembunyi=False):
    lab = LABEL[label]
    k = lab["quality"]
    warna = WARNA.get(lab["fruit"], "#7a7067")
    bars = "".join(
        f'<li><span>{esc(t["label"])}</span><div class="bar"><i style="width:{t["p"] * 100:.1f}%"></i></div>'
        f'<em>{"<1%" if t["p"] < 0.01 else pct(t["p"])}</em></li>' for t in top3)
    return (f'<div class="cmp-col" style="--model:{C_MODEL.get(nama, "#888")};--fruit:{warna}">'
            f'<div class="cmp-head"><b>{esc(nama)}</b><span>{"hasil utama" if utama else "pembanding"}</span></div>'
            f'<div class="cmp-img"><img src="{cam_src}" alt="Grad-CAM {esc(nama)}"></div>'
            f'<div class="cmp-verdict">{ikon(lab["fruit"], 34)}<div><p class="r-name">{esc(lab["fruit_id"])}</p>'
            f'{vonis(k, conf, sembunyi)}</div>'
            + ('<p class="cmp-conf"><b>?</b></p></div>' if sembunyi else f'<p class="cmp-conf"><b>{pct(conf, 1)}</b><span>yakin</span></p></div>')
            + (f'<p class="pct-hide">{CATATAN_BUKAN_BUAH}</p></div>' if sembunyi else f'<ul class="bars">{bars}</ul></div>'))


def panel_banding(r, b):
    sama = b["label"] == r["pred_label"]
    k_sama = LABEL[b["label"]]["quality"] == r["kondisi"]
    if r["ragu"]:
        pesan = ('<b>Hasil utama belum yakin.</b> Kedua model tetap memilih salah satu dari 10 kelas, '
                 'jadi vonis dan persentasenya disembunyikan. Grad-CAM tetap ditampilkan untuk melihat bagian yang diperhatikan.')
    elif r["ragu"]:
        pesan = ('<b>Hasil utama belum yakin.</b> Lihat juga keyakinan model pembanding. Kalau dua-duanya rendah, '
                 'kemungkinan foto ini bukan buah yang dikenal atau perlu difoto ulang.')
    elif sama:
        pesan = (f'<b>Keduanya sepakat:</b> {esc(r["buah"])}, {"masih bagus" if r["kondisi"] == "good" else "sudah busuk"}. '
                 'Coba lihat Grad-CAM-nya, bagian yang diperhatikan tiap model bisa beda.')
    elif k_sama:
        pesan = '<b>Beda pendapat soal jenis buah</b>, tapi sama-sama menilai kondisinya ' + ("masih bagus." if r["kondisi"] == "good" else "sudah busuk.")
    else:
        pesan = '<b>Beda pendapat.</b> Kalau dua model nggak sepakat, sebaiknya foto diulang dengan cahaya lebih terang.'
    kiri = kolom_model(r["model"], r["pred_label"], r["keyakinan"], r["top3"], to_data_uri(r["cam"]), True, r["ragu"])
    kanan = kolom_model(b["model"], b["label"], b["confidence"], b["top3"], b["cam"], False, r["ragu"])
    return (f'<div class="cmp"><div class="cmp-banner {"ok" if sama and not r["ragu"] else "beda"}">{pesan}</div>'
            f'<div class="cmp-grid">{kiri}{kanan}</div>'
            f'<p class="note">Gambar di atas adalah Grad-CAM: makin merah, makin berpengaruh ke keputusan model. '
            f'Pembanding dihitung dari foto yang tersimpan dan tidak menambah riwayat.</p></div>')


def bingkai(src, kondisi=None, warna=None, scan=False):
    stamp = f'<div class="stamp {kondisi}">{"Bagus" if kondisi == "good" else "Busuk"}</div>' if kondisi else ""
    # ikon kaca pembesar netral: sebelum hasil keluar belum ada tebakan buah apa pun
    lup = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff8ec" stroke-width="2.2" stroke-linecap="round">'
           '<circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21"/></svg>') if scan else ""
    pindai = f'<div class="scan"><i></i><span>{lup}Sebentar, lagi diperhatikan…</span></div>' if scan else ""
    gaya = f' style="--fruit:{warna}"' if warna else ""
    kelas = "frame tinted" if warna else "frame"
    return f'<div class="{kelas}"{gaya}><img src="{src}" alt="foto buah">{pindai}{stamp}</div>'


def polaroid(r, i):
    rot = [-2, 1.5, -.5][i % 3]
    benar = "" if r["benar"] is None else (" · sesuai label" if r["benar"] else " · meleset")
    return (f'<div class="polaroid" style="--tape:{r["warna"]};--r:{rot}deg"><img src="{to_data_uri(r["mini"])}" alt="">'
            + ('<i class="mini-stamp ragu">bukan buah</i>' if r["bukan_buah"] else
               '<i class="mini-stamp ragu">belum yakin</i>' if r["ragu"] else
               f'<i class="mini-stamp {r["kondisi"]}">{"bagus" if r["kondisi"] == "good" else "busuk"}</i>')
            + f'<span class="cap">{"Bukan buah" if r["bukan_buah"] else esc(r["buah"]) + ("?" if r["ragu"] else "")}</span><small>{r["jam"]} · {"tidak dinilai" if r["bukan_buah"] else ("belum yakin" if r["ragu"] else "yakin " + pct(r["keyakinan"]))}{benar}</small></div>')


def foto_compare(r, key):
    """Bingkai foto + slider di bawahnya. Kiri garis Grad-CAM, kanan garis foto asli."""
    ph = st.empty()
    x = st.slider("Geser garisnya: kiri Grad-CAM, kanan foto asli. Makin merah, makin berpengaruh ke keputusan model.",
                  0, 100, 50, key=key)
    ph.markdown(bingkai(to_data_uri(compare(Image.open(io.BytesIO(r["img"])), Image.open(io.BytesIO(r["cam"])), x)), None if r["ragu"] else r["kondisi"], r["warna"]),
                unsafe_allow_html=True)


# ------------------------------------------------------------------ halaman: cek foto
DAUN = ('<svg viewBox="0 0 24 24" width="{s}" height="{s}"><path d="M4 20C4 10 10 4 20 4c0 10-6 16-16 16z" fill="{c}"/>'
        '<path d="M5 19 16 8" stroke="#fff" stroke-opacity=".55" stroke-width="1.3" fill="none"/></svg>')


def keranjang():
    """Buah melayang + daun yang ikut melayang + bentuk warna lembut di belakangnya."""
    buah = "".join(f'<span class="float f{i + 1}">{ikon_muka(k, 128 if i == 4 else 104)}</span>' for i, k in enumerate(BUAH))
    daun = "".join(f'<span class="leaf l{i}">{DAUN.format(s=sz, c=c)}</span>'
                   for i, (sz, c) in enumerate([(26, "#7fb540"), (18, "#9cc34f"), (22, "#5f9a46"), (16, "#86ad3f"), (20, "#6fa834")]))
    titik = "".join(f'<span class="dot d{i}"></span>' for i in range(6))
    return (f'<div class="basket"><span class="blob b1"></span><span class="blob b2"></span><span class="blob b3"></span>'
            f'{titik}{daun}{buah}<span class="basket-shadow"></span></div>')


def ranting():
    """Ranting berdaun yang menjuntai dari pojok kiri dan kanan atas. Cuma tampil di layar lebar."""
    daun = [(30, 22, -20, 1.0, "#9dbd72"), (62, 40, 25, .9, "#86ad5c"), (92, 52, -35, 1.1, "#a9c47f"),
            (118, 76, 40, .95, "#8fb36a"), (128, 112, -55, 1.05, "#9dbd72"), (126, 150, 70, .9, "#86ad5c"),
            (116, 186, -80, 1.0, "#a9c47f"), (104, 220, 95, .85, "#8fb36a"), (96, 248, -100, .8, "#9dbd72"),
            (48, 26, 150, .8, "#a9c47f"), (140, 96, 120, .8, "#86ad5c"),
            (80, 14, -60, .75, "#8fb36a"), (132, 170, 160, .75, "#a9c47f"), (110, 238, 120, .7, "#86ad5c"),
            # bagian bawah yang menjuntai lebih panjang
            (92, 282, 80, .9, "#86ad5c"), (100, 312, -95, .85, "#a9c47f"), (110, 344, 75, .8, "#9dbd72"),
            (114, 376, -105, .8, "#8fb36a"), (108, 406, 85, .7, "#a9c47f"), (100, 432, -100, .65, "#86ad5c"),
            (104, 296, 160, .65, "#9dbd72"), (118, 360, 10, .6, "#86ad5c")]
    lembar = "".join(
        f'<g transform="translate({x} {y}) rotate({r}) scale({sc * 1.35:.2f})">'
        f'<path d="M0 0C6 -10 22 -12 34 -2C22 8 8 8 0 0z" fill="{c}"/>'
        f'<path d="M2 0H28" stroke="#fffaf0" stroke-opacity=".5" stroke-width="1"/></g>'
        for x, y, r, sc, c in daun)
    batang = ('<path d="M-6 10C40 18 90 30 120 62S134 150 122 200S100 250 94 262S108 320 114 360S104 420 98 444" '
              'stroke="#a88a62" stroke-width="3.2" fill="none" stroke-linecap="round" opacity=".8"/>'
              '<path d="M58 30C64 18 74 10 88 8" stroke="#a88a62" stroke-width="2" fill="none" stroke-linecap="round" opacity=".8"/>')
    svg = (f'<svg viewBox="0 0 200 460" aria-hidden="true"><g class="ayun">{batang}{lembar}'
           f'<circle cx="108" cy="232" r="7" fill="{WARNA["orange"]}" opacity=".85"/>'
           f'<circle cx="131" cy="128" r="6" fill="{WARNA["apple"]}" opacity=".8"/>'
           f'<circle cx="117" cy="392" r="6" fill="{WARNA["apple"]}" opacity=".8"/></g></svg>')
    return f'<div class="ranting kiri">{svg}</div><div class="ranting kanan">{svg}</div>'


def _pindah(hal):
    if hal == "cek":
        st.query_params.pop("hal", None)
    else:
        st.query_params["hal"] = hal


def tombol_ke(hal, label, key, lebar=True):
    """Tombol pindah halaman (pengganti st.page_link)."""
    st.button(label, key=key, on_click=_pindah, args=(hal,), use_container_width=lebar)


def kebun(pohon_tampil=True):
    """Kebun selebar layar yang menyambung ke footer: pohon buah + rumput (halaman Cek foto) atau rumput saja. Daun goyang pelan, sesekali ada daun jatuh."""
    hijau = ["#6fa834", "#5d9330", "#86ad3f"]

    def tajuk(x, y, r, buah, n):
        lingkar = (f'<circle cx="{x - r * .55:.0f}" cy="{y + r * .15:.0f}" r="{r * .72:.0f}" fill="{hijau[1]}"/>'
                   f'<circle cx="{x + r * .55:.0f}" cy="{y + r * .2:.0f}" r="{r * .7:.0f}" fill="{hijau[0]}"/>'
                   f'<circle cx="{x:.0f}" cy="{y - r * .25:.0f}" r="{r * .8:.0f}" fill="{hijau[2]}"/>')
        pos = [(-.5, .25), (.45, .35), (.05, -.35), (-.15, .55), (.6, -.1)][:n]
        titik = "".join(f'<circle cx="{x + dx * r:.0f}" cy="{y + dy * r:.0f}" r="{max(4.5, r * .14):.1f}" fill="{buah}" stroke="#fffaf0" stroke-width="1.4"/>' for dx, dy in pos)
        return lingkar + titik

    def pohon(x, base, h, r, buah, n, d):
        top = base - h
        return (f'<g class="pohon" style="animation-delay:{d}s">'
                f'<path d="M{x - 4} {base}Q{x - 2} {top + r * .4:.0f} {x} {top + r * .2:.0f}Q{x + 2} {top + r * .4:.0f} {x + 4} {base}z" fill="#9a6b3f"/>'
                f'{tajuk(x, top, r, buah, n)}</g>')

    def pisang(x, base, d):
        daun = "".join(f'<path d="M{x} {base - 52}q{dx * .5} -22 {dx} {dy}q{-dx * .55} -2 {-dx} {-dy}z" fill="{c}"/>'
                       for dx, dy, c in [(-42, 6, hijau[0]), (40, 2, hijau[1]), (-26, -26, hijau[2]), (24, -30, hijau[0])])
        return (f'<g class="pohon" style="animation-delay:{d}s">'
                f'<path d="M{x - 4} {base}L{x - 3} {base - 54}h6L{x + 4} {base}z" fill="#8fa64a"/>{daun}'
                f'<path d="M{x + 3} {base - 46}q10 4 9 18q-8 -2 -9 -18z" fill="{WARNA["banana"]}"/>'
                f'<path d="M{x + 1} {base - 44}q6 6 2 18q-6 -6 -2 -18z" fill="#d49f17"/></g>')

    def rumput(x, base, s=1):
        return (f'<path d="M{x} {base}q-3 -{9 * s:.0f} -7 -{13 * s:.0f}M{x} {base}q0 -{11 * s:.0f} 1 -{16 * s:.0f}'
                f'M{x} {base}q4 -{8 * s:.0f} 8 -{12 * s:.0f}" stroke="#7fa64a" stroke-width="2" fill="none" stroke-linecap="round"/>')

    base, W = 128, 2400
    ragam = [("p", 70, 30, WARNA["apple"], 5), ("p", 52, 22, WARNA["orange"], 4), ("b",),
             ("p", 78, 33, "#d6dc63", 4), ("p", 50, 21, "#b9dd4f", 4), ("p", 66, 28, WARNA["apple"], 4), ("b",)]
    isi, semak_x = [], []
    for n, x in enumerate(range(60, W, 158)):
        jenis = ragam[n % len(ragam)]
        d = round(-((n * 1.3) % 5.5) - (time.time() % 11), 2)  # fase goyang ikut jam, jadi nyambung antar halaman
        if not pohon_tampil:
            break
        isi.append(pisang(x, base, d) if jenis[0] == "b" else pohon(x, base, jenis[1], jenis[2], jenis[3], jenis[4], d))
        semak_x.append(x + 80)
    warna_semak = [hijau[0], hijau[2], hijau[1]]
    semak = "".join(f'<ellipse cx="{x}" cy="{base - 2}" rx="{16 + (k * 7) % 8}" ry="{(16 + (k * 7) % 8) * .55:.0f}" '
                    f'fill="{warna_semak[k % 3]}" opacity=".85"/>' for k, x in enumerate(semak_x))
    rput = "".join(rumput(x, base + 2, .8 + (k * 37 % 30) / 100) for k, x in enumerate(range(25, W, 72)))
    tengah = [x for x in range(60, W, 158)]
    jatuh = ""
    if pohon_tampil:
        jatuh = "".join(f'<path class="gugur g{i}" d="M{x} {y}c5 -5 12 -5 14 0c-5 5 -12 5 -14 0z" fill="{c}"/>'
                        for i, (x, y, c) in enumerate([(tengah[7] + 5, 40, hijau[2]), (tengah[4] + 5, 62, hijau[0])]))
    tanah = (f'<path d="M0 {base}Q140 {base - 8} 300 {base - 2}T620 {base - 3}T1100 {base - 1}T1700 {base - 2}T{W} {base - 1}V150H0z" fill="#dfe8c6"/>'
             f'<path d="M0 {base + 6}Q260 {base} 560 {base + 5}T1100 {base + 3}T1700 {base + 4}T{W} {base + 3}V150H0z" fill="#d2deb4"/>')
    vb = f"0 0 {W} 150" if pohon_tampil else f"0 100 {W} 50"
    kelas = "kebun" if pohon_tampil else "kebun datar"
    return (f'<div class="{kelas}" aria-hidden="true"><svg viewBox="{vb}" preserveAspectRatio="xMidYMax slice">'
            f'{tanah}{semak}{"".join(isi)}{jatuh}{rput}</svg></div>')


def proses_antrian(ph):
    """Jalankan pengecekan yang sudah diantrikan sambil menampilkan animasi pemindai di bingkai foto."""
    ss = st.session_state
    job = ss.pop("antrian", None)
    if not job:
        return False
    ss.sumber_foto = "Upload foto"   # matikan kamera setelah foto diambil
    ph.markdown(bingkai(job["preview"], scan=True), unsafe_allow_html=True)
    st.empty()   # menggantikan kartu upload lama di bawahnya, supaya fotonya tidak tampil dobel selama dipindai
    if job["sumber"] == "contoh":   # klik dari foto contoh di bawah: gulir ke atas supaya animasinya terlihat
        components.html("<script>const f=window.parent.document.querySelector('.scan');"
                        "if(f){f.closest('.frame').scrollIntoView({behavior:'smooth',block:'center'});}</script>", height=0)
    t0 = time.time()
    cfg = settings()
    img = open_image(job["data"])
    hasil = predict(get_model(cfg["model"]), img)
    hasil["skor_buah"] = skor_buah(img, get_cek_buah())
    r = simpan(img, hasil, cfg["model"], job["nama"], job["sumber"], job.get("label"))
    sisa = 1.1 - (time.time() - t0)   # biar animasi pindai sempat terlihat
    if sisa > 0:
        time.sleep(sisa)
    ss.hasil_id = r["id"]
    if job.get("tebakan"):
        t = job["tebakan"]
        ss.tebakan = t
        ss.skor = {"you": ss.skor["you"] + (t == r["asli"]["quality"]),
                   "model": ss.skor["model"] + bool(r["benar"]), "n": ss.skor["n"] + 1}
    return True


def antrikan(data, nama, sumber, label=None, tebakan=None):
    preview = to_data_uri(thumb(open_image(data), 480))
    st.session_state.antrian = dict(data=data, nama=nama, sumber=sumber, label=label, tebakan=tebakan, preview=preview)
    st.session_state.hasil_id = None
    st.session_state.tebakan = None
    st.session_state.banding = None


def halaman_cek():
    nama = [v.lower() for v in BUAH.values()]
    kiri, kanan = st.columns([1.1, 1], vertical_alignment="center")
    with kiri:
        html(f"""<div class="hero"><p class="kicker">Klasifikasi jenis &amp; kualitas buah</p>
<h1>Masih segar,<br>atau sudah <span class="scribble">lewat</span>?</h1>
<p class="lead">Foto satu buah, lalu lihat jenisnya, kondisinya, dan bagian mana yang bikin model yakin.
Bisa untuk {', '.join(nama[:-1])}, dan {nama[-1]}.</p>
<p class="hero-data">Dilatih dan diuji dengan dataset FruitNet: 11.325 foto, 5 jenis buah, masing-masing kondisi baik dan buruk.</p>
<div class="hero-chips">{''.join(f'<span class="chip-f" style="--fruit:{WARNA[k]}">{ikon(k, 20)}{BUAH[k]}</span>' for k in BUAH)}</div></div>""")
    with kanan:
        html(keranjang())

    st.write("")
    ss = st.session_state
    foto, hasil = st.columns(2, gap="large")

    with foto:
        ph = st.empty()
        if proses_antrian(ph):
            st.rerun()
        r = get(ss.hasil_id) if ss.hasil_id else None
        if r:
            ph.empty()
            foto_compare(r, f"slider{r['id']}")
        elif ss.pending:
            ph.markdown(bingkai(to_data_uri(thumb(open_image(Path(ss.pending).read_bytes()), 480))), unsafe_allow_html=True)
        else:
            with st.container(key="uploadbox"):
                html('<div class="up-head"><div class="up-icons">' + "".join(ikon(k, 34) for k in BUAH) +
                     '</div><p class="up-title">Taruh foto buahnya di sini</p>'
                     '<p class="up-sub">Satu buah per foto, format JPG, PNG, atau WEBP.</p></div>')
                # kamera baru dibuat (dan menyala) hanya kalau "Pakai kamera" dipilih
                mode = st.segmented_control("Sumber foto", ["Upload foto", "Pakai kamera"], key="sumber_foto",
                                            label_visibility="collapsed") or "Upload foto"
                up = kam = None
                if mode == "Pakai kamera":
                    kam = st.camera_input("Ambil foto buah", label_visibility="collapsed", key=f"cam{ss.upload_key}")
                else:
                    up = st.file_uploader("Pilih foto", type=["jpg", "jpeg", "png", "webp"],
                                          key=f"up{ss.upload_key}", label_visibility="collapsed")
            berkas = up or kam
            if berkas is not None and berkas.file_id != ss.last_upload:
                ss.last_upload = berkas.file_id
                try:
                    antrikan(berkas.getvalue(), getattr(berkas, "name", "kamera.jpg"), "upload")
                except Exception:
                    st.error("Fotonya nggak bisa dibuka. Coba file lain.")
                else:
                    st.rerun()

    with hasil:
        r = get(ss.hasil_id) if ss.hasil_id else None
        if r:
            html(kartu_hasil(r, ss.tebakan))
            with st.container(key="aksi"):
                a, b = st.columns(2, vertical_alignment="center")
                if a.button("Mulai lagi", type="primary", use_container_width=True):
                    ss.hasil_id = None; ss.tebakan = None; ss.upload_key += 1; ss.banding = None; ss.banding_empat = False
                    st.rerun()
                with b.container(key="goldbtn_hasil"):
                    tombol_ke("riwayat", "Lihat semua riwayat", "ke_riwayat_hasil")
                lain = None if r["bukan_buah"] else model_lain(r["model"])   # bukan foto buah: tidak ada yang perlu dibandingkan
                if lain:
                    buka = ss.banding == r["id"]
                    with st.container(key="cmpbtn"):
                        if st.button(f"Tutup perbandingan" if buka else f"Bandingkan dengan {lain}",
                                     use_container_width=True, key="btn_banding"):
                            ss.banding = None if buka else r["id"]
                            st.rerun()
        elif ss.pending:
            html('<div class="guess"><p class="kicker">Tebak dulu</p><h2>Menurut kamu buah ini gimana?</h2>'
                 '<p class="muted">Pilih dulu, baru jawaban model dibuka.</p></div>')
            with st.container(key="guessbtn"):
                g1, g2 = st.columns(2)
                pilih = "good" if g1.button("Masih bagus", use_container_width=True, key="g_good") else None
                if g2.button("Sudah busuk", use_container_width=True, key="g_bad"):
                    pilih = "bad"
            if pilih:
                p = Path(ss.pending)
                ss.pending = None
                antrikan(p.read_bytes(), p.name, "contoh", p.parent.name, tebakan=pilih)
                st.rerun()
            if st.button("Batal, unggah foto sendiri"):
                ss.pending = None
                st.rerun()
        elif "antrian" not in ss:
            html("""<h2 style="font-size:1.6rem;margin:0;padding:0">Hasilnya nanti muncul di sini</h2>
<ol class="tips"><li><span><b>Satu buah</b> per foto, taruh di tengah.</span></li>
<li><span><b>Cahaya cukup</b>, latarnya polos kalau bisa.</span></li>
<li><span><b>Bagian yang memar</b> hadapkan ke kamera.</span></li></ol>
<p class="muted">Nggak ada foto? Pakai contoh di bawah.</p>""")

    # ---------------- perbandingan 2 model (hanya kalau diminta)
    r = get(ss.hasil_id) if ss.hasil_id else None
    if r and ss.banding == r["id"]:
        st.write("")
        with st.container(key="banding"):
            html(f'<p class="kicker">Perbandingan</p><h2 style="margin:0 0 4px;padding:0">{esc(r["model"])} vs {esc(model_lain(r["model"]))}</h2>')
            empat = False
            if ori_tersedia():
                empat = st.toggle("Tampilkan juga versi data asli saja (tanpa augmentasi)", key="banding_empat",
                                  help="Model yang dilatih hanya dengan foto asli. Dimuat saat dinyalakan saja.")
            with st.spinner("Model lain lagi memeriksa foto yang sama…"):
                try:
                    b = pembanding(r)
                    if empat:
                        utama = {"label": r["pred_label"], "confidence": r["keyakinan"], "cam": to_data_uri(r["cam"]),
                                 "model": r["model"], "ori": False}
                        hasil = [utama, b] + [pembanding(r, m, ori=True) for m in (r["model"], b["model"])]
                except Exception as e:
                    b = None
                    st.error(f"Model pembanding gagal dijalankan: {e}")
            if b:
                html(panel_empat(r, hasil) if empat else panel_banding(r, b))

    # ---------------- foto contoh (5 foto, satu per jenis buah)
    st.write(""); st.write("")
    with st.container(key="samples"):
        h1, h2, h3 = st.columns([3, 1.3, 0.9], vertical_alignment="bottom")
        h1.markdown("### Coba pakai foto contoh")
        h1.markdown('<p class="muted" style="margin-top:-10px">Satu foto per jenis buah, diambil acak dari data uji yang belum pernah dilihat model waktu latihan.</p>', unsafe_allow_html=True)
        tebak = h2.toggle("Mode tebak-tebakan", key="mode_tebak")
        with h3.container(key="goldbtn_ganti"):
            ganti = st.button("Ganti contoh", use_container_width=True)
        if ganti or ss.contoh is None:
            ss.contoh = [str(p) for p in contoh_demo()]
        if tebak:
            s_ = ss.skor
            html(f'<div class="score"><div><b>{s_["you"]}</b><span>tebakanmu benar</span></div><div class="vs">vs</div>'
                 f'<div><b>{s_["model"]}</b><span>model benar</span></div><div class="of">dari <b>{s_["n"]}</b> foto</div></div>')
        if not ss.contoh:
            st.info("Folder data/demo/ belum ada isinya.")
        else:
            per = 5
            for start in range(0, len(ss.contoh), per):
                cols = st.columns(per, gap="medium")
                for j, path in enumerate(ss.contoh[start:start + per]):
                    i = start + j
                    with cols[j]:
                        rot = [-2.5, 2, -1, 2.5, -1.5][i % 5]
                        html(f'<div class="sample" style="--r:{rot}deg"><img src="{_uri_kecil(path, Path(path).stat().st_mtime, 280)}" alt="contoh"></div>')
                        if st.button("Cek foto ini", key=f"contoh{i}", use_container_width=True):
                            ss.hasil_id = None; ss.tebakan = None
                            if tebak:
                                ss.pending = path
                            else:
                                pth = Path(path)
                                antrikan(pth.read_bytes(), pth.name, "contoh", pth.parent.name)
                            st.rerun()

    # ---------------- barusan dicek
    terakhir = semua(limit=5)
    if terakhir:
        st.write("")
        c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
        c1.markdown("### Barusan dicek")
        with c2.container(key="goldbtn_terakhir"):
            tombol_ke("riwayat", "Semua riwayat", "ke_riwayat_terakhir")
        html('<div class="polaroids">' + "".join(polaroid(x, i) for i, x in enumerate(terakhir)) + "</div>")



# ------------------------------------------------------------------ grafik (HTML/SVG, tanpa library tambahan)
C_BAGUS, C_BUSUK = "#3b7536", "#e0875a"
C_MODEL = {"CNN custom": "#a8731c", "MobileNetV2": "#2b6ea8"}


def legenda(items):
    return '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{esc(n)}</span>' for n, c in items) + "</div>"


def grafik_riwayat(data):
    total = len(data)
    baik = sum(r["kondisi"] == "good" for r in data)
    p = baik / total * 100
    donat = (f'<div class="donut" style="--p:{p:.1f};--a:{C_BAGUS};--b:{C_BUSUK}" title="{baik} bagus, {total - baik} busuk">'
             f'<div><b>{p:.0f}%</b><span>masih bagus</span></div></div>'
             f'<div class="donut-cap"><p><i style="background:{C_BAGUS}"></i><b>{baik}</b> masih bagus</p>'
             f'<p><i style="background:{C_BUSUK}"></i><b>{total - baik}</b> sudah busuk</p></div>')
    mx = max([sum(r["buah_key"] == k for r in data) for k in BUAH] + [1])
    baris = ""
    for k, nama in BUAH.items():
        sub = [r for r in data if r["buah_key"] == k]
        b = sum(r["kondisi"] == "good" for r in sub)
        n_bad = len(sub) - b
        seg = ""
        if b:
            seg += f'<i class="seg" style="width:{b / mx * 100:.2f}%;background:{C_BAGUS}" title="{nama}: {b} bagus"><em>{b}</em></i>'
        if n_bad:
            seg += f'<i class="seg" style="width:{n_bad / mx * 100:.2f}%;background:{C_BUSUK}" title="{nama}: {n_bad} busuk"><em class="dark">{n_bad}</em></i>'
        baris += (f'<li style="opacity:{1 if sub else .5}"><span class="hb-name">{ikon(k, 26)}{nama}</span>'
                  f'<div class="hb-track">{seg}</div><span class="hb-total">{len(sub)}</span></li>')
    return (f'<div class="chart-card riwayat-chart"><div class="rc-left">{donat}</div>'
            f'<div class="rc-right"><div class="chart-head"><p class="sec">Per jenis buah</p>'
            f'{legenda([("Masih bagus", C_BAGUS), ("Sudah busuk", C_BUSUK)])}</div><ul class="hbars">{baris}</ul></div></div>')


def read_json(name):
    p = REPORT_DIR / name
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


def grafik_metrik(perbandingan, lo=0.98):
    """Batang berpasangan CNN vs MobileNetV2 untuk akurasi dan macro F1. Sumbu dimulai dari 98%."""
    rentang = 1 - lo
    grup = ""
    for judul, kol in [("Akurasi", "Test accuracy"), ("Macro F1", "Macro F1")]:
        bars = ""
        for m in perbandingan:
            v = float(m[kol])
            w = max(0, (v - lo) / rentang * 100)
            bars += (f'<div class="gb-row" title="{esc(m["Model"])}: {pct(v, 2)}"><span class="gb-lab">{esc(m["Model"])}</span>'
                     f'<div class="gb-track"><i style="width:{w:.1f}%;background:{C_MODEL.get(m["Model"], "#888")}"></i></div>'
                     f'<b>{pct(v, 2)}</b></div>')
        grup += f'<div class="gb-group"><p class="gb-title">{judul}</p>{bars}</div>'
    ticks = "".join(f'<span style="left:{(t - lo) / rentang * 100:.1f}%">{pct(t, 1 if t < 1 else 0)}</span>'
                    for t in [lo, lo + rentang / 2, 1.0])
    return f'<div class="gbars">{grup}<div class="gb-axis"><div>{ticks}</div></div></div>'


def grafik_sebanding(perbandingan):
    """Hal yang lebih kecil lebih baik: ukuran, waktu latihan, waktu per foto. Tiap baris punya skalanya sendiri."""
    isi = ""
    for judul, kol, fmt in [("Ukuran file", "Ukuran file (MB)", lambda v: f"{v:.1f} MB".replace(".", ",")),
                            ("Lama latihan", "Waktu training (menit)", lambda v: f"{v:.0f} menit"),
                            ("Waktu per foto (CPU)", "Latensi (ms/gambar)", lambda v: f"{v / 1000:.1f} detik".replace(".", ",")),
                            ("Jumlah parameter", "Parameter", lambda v: f"{v / 1e6:.2f} juta".replace(".", ","))]:
        vals = [float(m[kol]) for m in perbandingan]
        mx = max(vals) or 1
        rows = "".join(
            f'<div class="gb-row" title="{esc(m["Model"])}: {fmt(v)}"><span class="gb-lab">{esc(m["Model"])}</span>'
            f'<div class="gb-track"><i style="width:{v / mx * 100:.1f}%;background:{C_MODEL.get(m["Model"], "#888")}"></i></div>'
            f'<b>{fmt(v)}</b></div>' for m, v in zip(perbandingan, vals))
        isi += f'<div class="gb-group"><p class="gb-title">{judul}</p>{rows}</div>'
    return f'<div class="gbars small">{isi}</div>'


def grafik_per_kelas(ms, lo=0.98):
    models = [m for m in C_MODEL if m in ms]
    if not models:
        return ""
    W, H, L, B, T = 760, 250, 46, 54, 14
    pw, ph = W - L - 10, H - B - T
    y = lambda v: T + ph * (1 - (max(v, lo) - lo) / (1 - lo))
    svg = ""
    for t in [lo, lo + (1 - lo) / 2, 1.0]:
        svg += (f'<line x1="{L}" x2="{W - 10}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                f'<text x="{L - 6}" y="{y(t) + 4:.1f}" text-anchor="end" class="tick">{pct(t, 0 if t == 1 else 1)}</text>')
    slot = pw / len(CLASSES)
    bw = min(16, (slot - 10) / len(models) - 2)
    for i, c in enumerate(CLASSES):
        lab = c["label"]
        x0 = L + i * slot + (slot - (bw + 2) * len(models)) / 2
        for j, m in enumerate(models):
            v = ms[m]["per_class_f1"].get(lab, 0)
            x = x0 + j * (bw + 2)
            yt = y(v)
            hgt = max(T + ph - yt, 1.5)
            svg += (f'<path d="M{x:.1f},{T + ph:.1f} V{yt + 4:.1f} q0,-4 4,-4 h{bw - 8:.1f} q4,0 4,4 V{T + ph:.1f} Z" '
                    f'fill="{C_MODEL[m]}"><title>{esc(c["display_name"])}, {m}: F1 {pct(v, 2)}</title></path>'
                    if hgt > 5 else
                    f'<rect x="{x:.1f}" y="{T + ph - 2:.1f}" width="{bw:.1f}" height="2" fill="{C_MODEL[m]}"><title>{esc(c["display_name"])}, {m}: F1 {pct(v, 2)}</title></rect>')
        cx = L + i * slot + slot / 2
        svg += (f'<text x="{cx:.1f}" y="{T + ph + 18}" text-anchor="middle" class="xl">{esc(BUAH[c["fruit"]])}</text>'
                f'<text x="{cx:.1f}" y="{T + ph + 34}" text-anchor="middle" class="xs">{"baik" if c["quality"] == "good" else "busuk"}</text>')
    return (f'<div class="chart-card">{legenda([(m, C_MODEL[m]) for m in models])}'
            f'<svg viewBox="0 0 {W} {H}" class="svgchart" role="img" aria-label="F1 per kelas">{svg}</svg></div>')


def grafik_latihan(hist):
    """Akurasi validasi per epoch untuk kedua model."""
    hist = {m: h for m, h in hist.items() if h and h.get("val_accuracy")}
    if not hist:
        return ""
    W, H, L, B, T, R = 760, 270, 46, 40, 14, 120
    pw, ph = W - L - R, H - B - T
    n_max = max(len(h["val_accuracy"]) for h in hist.values())
    lo = 0.5
    x = lambda i: L + pw * (i / max(n_max - 1, 1))
    y = lambda v: T + ph * (1 - (max(v, lo) - lo) / (1 - lo))
    svg = ""
    for t in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        svg += (f'<line x1="{L}" x2="{L + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                f'<text x="{L - 6}" y="{y(t) + 4:.1f}" text-anchor="end" class="tick">{t * 100:.0f}%</text>')
    for e in range(0, n_max + 1, 10):
        if e == 0:
            continue
        svg += f'<text x="{x(e - 1):.1f}" y="{T + ph + 20}" text-anchor="middle" class="tick">{e}</text>'
    svg += f'<text x="{L + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" class="xs">epoch ke-</text>'
    for m, h in hist.items():
        va = h["val_accuracy"]
        c = C_MODEL.get(m, "#888")
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(va))
        svg += f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        for i, v in enumerate(va):
            svg += (f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="7" fill="transparent" class="hit">'
                    f'<title>{m}, epoch {i + 1}: {pct(v, 2)}</title></circle>')
        ex, ey = x(len(va) - 1), y(va[-1])
        svg += (f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4.5" fill="{c}" stroke="#fffdf8" stroke-width="2"/>'
                f'<text x="{ex + 9:.1f}" y="{ey + (4 if m == "CNN custom" else -6):.1f}" class="endlab">{m} · {pct(va[-1], 1)}</text>')
    return (f'<div class="chart-card">{legenda([(m, C_MODEL.get(m, "#888")) for m in hist])}'
            f'<svg viewBox="0 0 {W} {H}" class="svgchart" role="img" aria-label="Akurasi validasi per epoch">{svg}</svg></div>')



# ------------------------------------------------------------------ 4 skenario (asli saja vs asli + augmentasi)
C_DATA = {"Asli + augmentasi": "#00897b", "Asli saja": "#b5651d"}


def read_ori_csv(name):
    p = REPORT_DIR / "ori" / name
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_ori_json(name):
    p = REPORT_DIR / "ori" / name
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


def batang(rows, fmt, lo=0.0, hi=None, axis=None):
    """rows: (label, nilai, warna). Batang horizontal dengan label langsung di ujung."""
    hi = hi if hi is not None else max(v for _, v, _ in rows) or 1
    isi = ""
    for lab, v, c in rows:
        w = max(0.0, (v - lo) / (hi - lo) * 100)
        isi += (f'<div class="gb-row wide" title="{esc(lab)}: {fmt(v)}"><span class="gb-lab">{esc(lab)}</span>'
                f'<div class="gb-track"><i style="width:{w:.1f}%;background:{c}"></i></div><b>{fmt(v)}</b></div>')
    if axis:
        isi += ('<div class="gb-axis wide"><div>' + "".join(
            f'<span style="left:{(t - lo) / (hi - lo) * 100:.1f}%">{lbl}</span>' for t, lbl in axis) + "</div></div>")
    return isi


def grafik_skenario(skn):
    def baris(kol):
        out = []
        for m in C_MODEL:
            for d in ("Asli saja", "Asli + augmentasi"):
                r = next((x for x in skn if x["Model"] == m and x["Data latih"] == d), None)
                if r:
                    out.append((f"{m} · {d.lower()}", float(r[kol]), C_DATA[d]))
        return out
    ax = [(0.98, "98%"), (0.99, "99%"), (1.0, "100%")]
    akurasi = batang(baris("Test accuracy"), lambda v: pct(v, 2), lo=0.98, hi=1.0, axis=ax)
    f1 = batang(baris("Macro F1"), lambda v: pct(v, 2), lo=0.98, hi=1.0, axis=ax)
    salah = batang(baris("Salah ditebak"), lambda v: f"{v:.0f} foto", lo=0, hi=max(float(x["Salah ditebak"]) for x in skn) * 1.15)
    waktu = batang(baris("Waktu training (menit)"), lambda v: f"{v:.0f} menit", lo=0)
    leg = legenda([(d, C_DATA[d]) for d in ("Asli saja", "Asli + augmentasi")])
    return (f'<div class="chart-card"><div class="chart-head"><p class="sec">Ketepatan di 1.624 foto test</p>{leg}</div>'
            f'<div class="gbars"><div class="gb-group"><p class="gb-title">Akurasi</p>{akurasi}</div>'
            f'<div class="gb-group"><p class="gb-title">Macro F1</p>{f1}</div></div></div>',
            f'<div class="chart-card"><div class="chart-head"><p class="sec">Salah tebak & lama latihan</p></div>'
            f'<div class="gbars small"><div class="gb-group"><p class="gb-title">Foto test yang salah ditebak (makin pendek makin baik)</p>{salah}</div>'
            f'<div class="gb-group"><p class="gb-title">Lama latihan di laptop</p>{waktu}</div></div></div>')


def grafik_latihan_data(model, h_aug, h_ori):
    """Akurasi validasi per epoch untuk satu model: asli saja vs asli + augmentasi."""
    seri = {d: h for d, h in (("Asli + augmentasi", h_aug), ("Asli saja", h_ori)) if h and h.get("val_accuracy")}
    if not seri:
        return ""
    W, H, L, B, T, R = 520, 240, 44, 38, 12, 20
    pw, ph = W - L - R, H - B - T
    n_max = max(len(h["val_accuracy"]) for h in seri.values())
    lo = min(0.9, min(min(h["val_accuracy"]) for h in seri.values()))
    lo = 0.5 if lo < 0.9 else 0.9
    x = lambda i: L + pw * (i / max(n_max - 1, 1))
    y = lambda v: T + ph * (1 - (max(v, lo) - lo) / (1 - lo))
    ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0] if lo == 0.5 else [0.9, 0.925, 0.95, 0.975, 1.0]
    svg = ""
    for t in ticks:
        svg += (f'<line x1="{L}" x2="{L + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                f'<text x="{L - 6}" y="{y(t) + 4:.1f}" text-anchor="end" class="tick">{pct(t, 0 if t * 100 % 1 == 0 else 1)}</text>')
    for e in range(5, n_max + 1, 5 if n_max <= 25 else 10):
        svg += f'<text x="{x(e - 1):.1f}" y="{T + ph + 18}" text-anchor="middle" class="tick">{e}</text>'
    svg += f'<text x="{L + pw / 2:.1f}" y="{H - 3}" text-anchor="middle" class="xs">epoch ke-</text>'
    for d, h in seri.items():
        va, c = h["val_accuracy"], C_DATA[d]
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(va))
        svg += f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        for i, v in enumerate(va):
            svg += (f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="6" fill="transparent" class="hit">'
                    f'<title>{model}, {d.lower()}, epoch {i + 1}: {pct(v, 2)}</title></circle>')
        svg += f'<circle cx="{x(len(va) - 1):.1f}" cy="{y(va[-1]):.1f}" r="4" fill="{c}" stroke="#fffdf8" stroke-width="2"/>'
    akhir = " · ".join(f'{d.lower()} {pct(h["val_accuracy"][-1], 1)}' for d, h in seri.items())
    leg = legenda([(d, C_DATA[d]) for d in ("Asli saja", "Asli + augmentasi") if d in seri])
    return (f'<div class="chart-card"><div class="chart-head"><p class="sec">{esc(model)}</p>{leg}</div>'
            f'<svg viewBox="0 0 {W} {H}" class="svgchart" role="img" aria-label="Akurasi validasi {esc(model)}">{svg}</svg>'
            f'<p class="note">Epoch terakhir: {akhir}</p></div>')


def bagian_skenario():
    skn = read_ori_csv("perbandingan_4_skenario.csv")
    if not skn:
        return
    st.write("")
    st.markdown("### Pengaruh augmentasi: 4 skenario")
    html('<p class="muted" style="margin-top:-8px">Kedua model juga dilatih ulang hanya dengan 7.577 foto asli (tanpa '
         'augmentasi), dengan setelan yang sama. Keempatnya diuji dengan foto test yang sama.</p>')
    a, b = st.columns([1.15, 1], gap="large")
    kiri, kanan = grafik_skenario(skn)
    a.markdown(kiri, unsafe_allow_html=True)
    b.markdown(kanan, unsafe_allow_html=True)

    mc = read_ori_csv("mcnemar_augmentasi.csv")
    if mc:
        teks = []
        for r in mc:
            p = float(r["p-value"])
            teks.append(f'<b>{esc(r["Model"])}</b>: dengan augmentasi {r["Benar hanya saat + augmentasi"]} foto jadi benar, '
                        f'{r["Benar hanya saat asli saja"]} foto jadi salah (p = {f"{p:.3f}".replace(".", ",")}, '
                        f'{"signifikan" if p < 0.05 else "belum signifikan"})')
        naik = []
        for m in C_MODEL:
            acc = {x["Data latih"]: float(x["Test accuracy"]) for x in skn if x["Model"] == m}
            if len(acc) == 2:
                naik.append(acc["Asli + augmentasi"] > acc["Asli saja"])
        sig = any(float(r["p-value"]) < 0.05 for r in mc)
        if naik and all(naik):
            awal = "Augmentasi menaikkan akurasi kedua model."
        elif naik and not any(naik):
            awal = "Augmentasi tidak menaikkan akurasi di sini."
        else:
            awal = "Pengaruh augmentasi berbeda di tiap model."
        akhir = ("Selisihnya signifikan secara statistik." if sig else
                 "Selisihnya kecil dan belum signifikan secara statistik, jadi bisa saja karena kebetulan.")
        html(f'<div class="cmp-banner ok" style="margin-top:16px">{awal} Uji McNemar: ' + "; ".join(teks) + f'. {akhir}</div>')

    st.markdown("#### Akurasi validasi selama latihan")
    html('<p class="muted" style="margin-top:-8px">Arahkan kursor ke garis untuk melihat angka tiap epoch.</p>')
    c1, c2 = st.columns(2, gap="large")
    pasang = [("CNN custom", "cnn_history.json", "cnn_ori_history.json"),
              ("MobileNetV2", "mobilenetv2_history.json", "mobilenetv2_ori_history.json")]
    for col, (m, f_aug, f_ori) in zip((c1, c2), pasang):
        col.markdown(grafik_latihan_data(m, read_json(f_aug), read_ori_json(f_ori)), unsafe_allow_html=True)

# ------------------------------------------------------------------ halaman: riwayat
@st.dialog("Detail pengecekan", width="large")
def dialog_detail(cid):
    r = get(cid)
    if not r:
        st.write("Data tidak ditemukan.")
        return
    a, b = st.columns(2, gap="large")
    with a:
        foto_compare(r, f"sl{cid}")
    with b:
        html(kartu_hasil(r))
        html(f'<dl class="meta" style="margin-top:14px"><dt>Waktu</dt><dd>{tgl(r["tanggal"])}, {r["jam"]}</dd>'
             f'<dt>Nama file</dt><dd>{esc(r["nama_file"] or "-")}</dd>'
             f'<dt>Sumber</dt><dd>{"Foto contoh dari data uji" if r["sumber"] == "contoh" else "Diunggah"}</dd></dl>')


def halaman_riwayat():
    data = semua()
    html('<p class="kicker">Riwayat</p>')
    if not data:
        st.markdown("# Belum ada yang dicek")
        st.markdown('<p class="lead">Riwayat akan terisi setelah kamu mengecek foto. Riwayatnya cuma bisa dilihat olehmu dan hilang kalau halaman di-refresh.</p>', unsafe_allow_html=True)
        with st.container(key="goldbtn_kosong"):
            tombol_ke("cek", "Mulai cek foto", "ke_cek_kosong", lebar=False)
        return
    buah = [r for r in data if not r["bukan_buah"]]   # foto yang bukan buah tidak ikut dihitung sebagai buah
    n_bukan = len(data) - len(buah)
    baik = sum(r["kondisi"] == "good" for r in buah)
    ragu = sum(r["ragu"] for r in buah)
    st.markdown(f"# {len(buah)} buah sudah dicek")
    html(f'<p class="lead"><b style="color:var(--good)">{baik}</b> masih bagus, <b style="color:var(--bad)">{len(buah) - baik}</b> sudah busuk.'
         + (f" {ragu} di antaranya hasilnya kurang meyakinkan." if ragu else "")
         + (f" Ada juga {n_bukan} foto yang bukan buah, tidak ikut dihitung." if n_bukan else "") + "</p>"
         + f'<p class="note" style="margin-top:4px !important">Riwayat ini cuma bisa dilihat olehmu dan hilang kalau halaman di-refresh. '
         f'Yang disimpan paling banyak {BATAS_RIWAYAT} pengecekan terakhir.</p>')

    if buah:
        html(grafik_riwayat(buah))

    st.write("")
    with st.container(key="filterbar"):
        f1, f2 = st.columns([2.2, 1.4], vertical_alignment="bottom")
    # satu pilihan sekali klik; "Semua" untuk melepas filter
    pilih_buah = f1.pills("Jenis buah", ["semua"] + list(BUAH), format_func=lambda k: "Semua" if k == "semua" else BUAH[k],
                          selection_mode="single", default="semua", key="f_buah1") or "semua"
    pilih_kondisi = f2.segmented_control("Kondisi", ["Semua", "Masih bagus", "Sudah busuk"], default="Semua", key="f_kondisi") or "Semua"
    rows = [r for r in data if (pilih_buah == "semua" or (r["buah_key"] == pilih_buah and not r["bukan_buah"]))
            and (pilih_kondisi == "Semua" or ((r["kondisi"] == "good") == (pilih_kondisi == "Masih bagus") and not r["bukan_buah"]))]

    # tampilkan 5 terbaru dulu; ringkasan, grafik, dan filter tetap memakai seluruh riwayat
    BATAS = 5
    lengkap = st.session_state.get("riwayat_lengkap", False)
    tampil = rows if lengkap else rows[:BATAS]
    hari = {}
    for r in tampil:
        hari.setdefault(r["tanggal"], []).append(r)
    # key ikut filter supaya isi galeri lama langsung diganti, tidak tertinggal di layar
    with st.container(key=f"gallery_{pilih_buah}_{pilih_kondisi.replace(' ', '_')}"):
        if not rows:
            nama_buah = "" if pilih_buah == "semua" else BUAH[pilih_buah].lower() + " "
            kond = "" if pilih_kondisi == "Semua" else f" yang {pilih_kondisi.lower()}"
            html(f'<div class="empty-filter">Belum ada foto {nama_buah}{kond} di riwayat.</div>')
        for tanggal, isi in hari.items():
            total = sum(1 for x in rows if x["tanggal"] == tanggal)
            jumlah = f"{total} foto" if total == len(isi) else f"{len(isi)} dari {total} foto"
            html(f'<p class="sec" style="margin-top:28px">{tgl(tanggal)} · {jumlah}</p>')
            per = 5
            for start in range(0, len(isi), per):
                cols = st.columns(per, gap="medium")
                for j, r in enumerate(isi[start:start + per]):
                    with cols[j]:
                        html(polaroid(r, start + j))
                        if st.button("lihat detail", key=f"d{r['id']}", use_container_width=True):
                            dialog_detail(r["id"])
    if len(rows) > BATAS:
        st.write("")
        _, tengah, _ = st.columns([1.3, 1, 1.3])
        with tengah.container(key="goldbtn_semua"):
            label = "Tampilkan 5 terbaru saja" if lengkap else f"Lihat semua riwayat ({len(rows)})"
            if st.button(label, use_container_width=True):
                st.session_state.riwayat_lengkap = not lengkap
                st.rerun()

    st.write(""); st.write("")
    with st.popover("Hapus semua riwayat"):
        st.write("Semua riwayat dan fotonya akan dihapus. Ini tidak bisa dibatalkan.")
        if st.button("Ya, hapus semua", type="primary"):
            hapus_semua()
            st.session_state.hasil_id = None
            st.rerun()


# ------------------------------------------------------------------ halaman: tentang model
SALAH_DIR = ROOT / "assets" / "salah_tebak"


def galeri_salah_tebak(ambang):
    """Foto uji yang salah ditebak model terbaik, lengkap dengan Grad-CAM. Semua file ada di assets/, jadi tetap jalan tanpa data/raw."""
    meta_path = SALAH_DIR / "salah_tebak.json"
    if not meta_path.exists():
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    items = [k for k in meta.get("kesalahan", []) if (SALAH_DIR / k["foto"]).exists() and (SALAH_DIR / k["gradcam"]).exists()]
    if not items:
        return

    def gambar(nama):
        p = SALAH_DIR / nama
        return _uri_kecil(str(p), p.stat().st_mtime, 240)

    kartu = []
    for k in items:
        ragu = float(k["yakin"]) < ambang
        tanda = f'<span class="err-chip">{esc(k["jenis"])}</span>'
        if ragu:
            tanda += '<span class="err-chip ragu">kurang yakin</span>'
        kartu.append(
            '<div class="err-card"><div class="err-pics">'
            f'<figure><img src="{gambar(k["foto"])}" alt="Foto {esc(k["asli"])}"><figcaption>Foto</figcaption></figure>'
            f'<figure><img src="{gambar(k["gradcam"])}" alt="Grad-CAM"><figcaption>Grad-CAM</figcaption></figure></div>'
            f'<div class="err-rows"><p><span>Asli</span><b>{esc(k["asli"])}</b></p>'
            f'<p><span>Ditebak</span><b class="miss">{esc(k["tebakan"])}</b><em>{pct(k["yakin"])}</em></p></div>'
            f'<div class="err-chips">{tanda}</div><p class="err-note">{esc(k["catatan"])}</p></div>')
    n_ragu = sum(1 for k in items if float(k["yakin"]) < ambang)
    st.write("")
    st.markdown("### Galeri salah tebak")
    html(f'<p class="muted" style="margin-top:-8px">Semua foto uji yang salah ditebak {esc(meta.get("model", "model terbaik"))}, '
         f'yaitu {len(items)} dari 1.624 foto. Kiri foto aslinya, kanan Grad-CAM untuk tebakan model: makin merah, makin berpengaruh.</p>'
         '<div class="err-grid">' + "".join(kartu) + "</div>"
         '<p class="note">Pola yang paling sering: salah menilai kondisi, bukan salah jenis buah. '
         + (f'{n_ragu} di antaranya punya peluang di bawah batas kurang yakin ({pct(ambang)}), '
            'jadi untuk foto seperti itu aplikasi akan memberi peringatan.' if n_ragu else '') + '</p>')


def halaman_tentang():
    cfg = settings()
    html('<p class="kicker">Tentang model</p>')
    st.markdown("# Di balik layar")
    html(f'<p class="lead">Ada dua model yang dilatih dengan dataset FruitNet: CNN yang disusun sendiri dan MobileNetV2 '
         f'(transfer learning). Keduanya mengenali {len(BUAH)} jenis buah, masing-masing dalam kondisi baik atau busuk, '
         f'jadi totalnya {len(BUAH) * 2} kelas.</p><div style="display:flex;gap:6px">'
         + "".join(ikon(k, 40) for k in BUAH) + "</div>")
    st.write("")

    perbandingan = read_csv("model_comparison.csv")
    split = read_csv("split_distribution.csv")
    ms = read_json("metrics_summary.json") or {}
    if perbandingan:
        uji = split[-1]["test"] if split else ""
        terbaik = max(perbandingan, key=lambda m: float(m["Test accuracy"]))
        st.markdown("### CNN custom vs MobileNetV2")
        html(f'<p class="muted" style="margin-top:-8px">Diuji dengan {uji} foto yang tidak pernah dilihat model saat latihan. '
             f'Dua-duanya hampir sempurna, jadi sumbu akurasi dimulai dari 98% supaya bedanya kelihatan.</p>')
        a, b = st.columns([1.15, 1], gap="large")
        with a:
            html('<div class="chart-card"><div class="chart-head"><p class="sec">Ketepatan</p>'
                 + legenda([(m["Model"], C_MODEL.get(m["Model"], "#888")) for m in perbandingan]) + "</div>"
                 + grafik_metrik(perbandingan)
                 + f'<p class="note">{esc(terbaik["Model"])} unggul tipis. Uji McNemar p = {ms.get("mcnemar_p_value", "-")}, '
                   f'artinya bedanya belum signifikan secara statistik.</p></div>')
        with b:
            html('<div class="chart-card"><div class="chart-head"><p class="sec">Biaya (makin pendek makin hemat)</p></div>'
                 + grafik_sebanding(perbandingan) + "</div>")
        aktif = cfg["model"]
        html(f'<p class="muted" style="margin-top:10px">Model yang dipakai sekarang: <b style="color:{C_MODEL.get(aktif, "inherit")}">{esc(aktif)}</b>. '
             f'Bisa diganti di bagian Pengaturan di bawah.</p>')

    if ms:
        st.write("")
        st.markdown("### F1 per kelas")
        html('<p class="muted" style="margin-top:-8px">Seberapa tepat tiap model di tiap kelas. Arahkan kursor ke batang untuk melihat angkanya.</p>')
        html(grafik_per_kelas(ms))

    hist = {"CNN custom": read_json("cnn_history.json"), "MobileNetV2": read_json("mobilenetv2_history.json")}
    lat = grafik_latihan(hist)
    if lat:
        st.write("")
        st.markdown("### Perjalanan selama latihan")
        html('<p class="muted" style="margin-top:-8px">Akurasi di data validasi setiap epoch. MobileNetV2 sudah pintar dari awal '
             'karena membawa pengetahuan dari ImageNet, CNN custom belajar dari nol jadi naiknya bertahap.</p>')
        html(lat)

    bagian_skenario()

    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("### Yang paling sering tertukar")
        kesalahan = read_csv("error_pairs_best_model.csv")
        if kesalahan:
            html('<p class="muted" style="margin-top:-8px">Kesalahan model terbaik di data uji. Kebanyakan salah di kondisi (baik vs busuk), bukan di jenis buah.</p>'
                 '<ul class="mistakes">' + "".join(
                     f'<li><span>{esc(k["Label sebenarnya"])}</span><span class="arrow">terbaca</span>'
                     f'<span>{esc(k["Diprediksi sebagai"])}</span><b>{k["Jumlah"]}×</b></li>' for k in kesalahan) + "</ul>")
        else:
            st.caption("Laporan kesalahan belum ada. Jalankan notebook dulu.")
    with b:
        st.markdown("### Uji dengan foto contoh")
        contoh = [r for r in semua() if r["sumber"] == "contoh"]
        if contoh:
            benar = sum(1 for r in contoh if r["benar"])
            html(f'<p class="big">{benar} dari {len(contoh)} <small>cocok dengan label aslinya</small></p>')
            salah = [r for r in contoh if r["benar"] is False][:10]
            if salah:
                html('<ul class="mistakes">' + "".join(
                    f'<li><span>{esc(r["asli"]["display_name"])}</span><span class="arrow">terbaca</span>'
                    f'<span>{esc(r["buah"])} - {"Baik" if r["kondisi"] == "good" else "Buruk"}</span><b>{pct(r["keyakinan"])}</b></li>'
                    for r in salah) + "</ul>")
        else:
            st.caption("Belum ada. Klik salah satu foto contoh di halaman Cek foto.")

    galeri_salah_tebak(cfg["ambang"])

    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("### Cara kerjanya")
        st.markdown(f"""1. Foto diperkecil jadi {INPUT_SIZE}×{INPUT_SIZE} piksel.
2. Model menghitung peluang untuk tiap kelas, lalu yang paling tinggi jadi jawabannya.
3. Kalau peluangnya di bawah {pct(cfg['ambang'])}, hasilnya ditandai kurang yakin.
4. Grad-CAM melihat lapisan konvolusi terakhir untuk menandai bagian foto yang paling berpengaruh.""")
        st.caption(f"Model cuma kenal {', '.join(BUAH.values())}. Foto buah lain tetap akan dipaksa masuk ke salah satu kelas itu.")
    with b:
        st.markdown("### Pengaturan")
        with st.form("pengaturan", border=False):
            model = st.selectbox("Model yang dipakai", MODEL_NAMES, index=MODEL_NAMES.index(cfg["model"]),
                                 format_func=lambda n: n + (" (terbaik)" if n == DEFAULT_MODEL else ""))
            ambang = st.number_input('Batas "kurang yakin"', 0.30, 0.99, cfg["ambang"], 0.05)
            if st.form_submit_button("Simpan"):
                set_setting("model", model)
                set_setting("ambang", ambang)
                st.success("Tersimpan. Berlaku untuk pengecekan berikutnya.")


# ------------------------------------------------------------------ navigasi
# Satu halaman Streamlit saja; menu cuma mengganti nilai ?hal=... Dengan begitu isi lama tetap tampil
# sampai isi baru siap (st.navigation mengosongkan layar dulu waktu pindah halaman, jadi kelihatan berkedip).
HALAMAN = {"cek": ("Cek foto", halaman_cek), "riwayat": ("Riwayat", halaman_riwayat), "tentang": ("Tentang model", halaman_tentang)}
hal = st.query_params.get("hal", "cek")
if hal not in HALAMAN:
    hal = "cek"

# ranting pojok dirender sebelum halaman, supaya elemennya tetap sama waktu pindah halaman (animasinya nggak mulai ulang)
html(ranting())

# Pindah halaman terjadi langsung di browser, tanpa menunggu server: ketiga halaman selalu dirender,
# lalu yang tampil diatur oleh atribut data-hal di <html>. Klik menu dicegat sebelum sampai ke Streamlit,
# jadi tidak ada rerun. Riwayat tetap ikut terbarui karena setiap pengecekan foto merender ulang semua halaman.
KE_HAL = {"ke_riwayat_hasil": "riwayat", "ke_riwayat_terakhir": "riwayat", "ke_cek_kosong": "cek"}
sembunyi = " ".join(f'html[data-hal="{a}"] .st-key-hal_{b}' + ("," if True else "") for a in HALAMAN for b in HALAMAN if a != b)
aktif = ",".join(f'html[data-hal="{a}"] .st-key-nav_{a} .stButton > button' for a in HALAMAN)
aktif_p = ",".join(f'html[data-hal="{a}"] .st-key-nav_{a} .stButton > button p' for a in HALAMAN)
baktif = ",".join(f'html[data-hal="{a}"] [data-testid="stPopoverBody"] .st-key-bnav_{a} .stButton > button' for a in HALAMAN)
baktif_p = ",".join(f'html[data-hal="{a}"] [data-testid="stPopoverBody"] .st-key-bnav_{a} .stButton > button p' for a in HALAMAN)
st.markdown(
    "<style>"
    + sembunyi.rstrip(",") + "{display:none !important;}"
    # sebelum skrip di browser jalan: pakai halaman dari alamat (?hal=...)
    + ",".join(f'html:not([data-hal]) .st-key-hal_{b}' for b in HALAMAN if b != hal) + "{display:none !important;}"
    + f'html:not([data-hal]) .st-key-nav_{hal} .stButton > button,{aktif}' + "{background:var(--ink) !important;border-color:var(--ink) !important;}"
    + f'html:not([data-hal]) .st-key-nav_{hal} .stButton > button p,{aktif_p}' + "{color:#fff8ec !important;}"
    + baktif + "{background:#2b241c !important;}" + baktif_p + "{color:#fffaf0 !important;}"
    + ('html[data-hal="cek"] .kebun-lain, html:not([data-hal="cek"]) .kebun-cek{display:none;}'
       if True else "")
    + "</style>", unsafe_allow_html=True)
components.html(
    "<script>const w=window.parent,d=w.document,root=d.documentElement;"
    f"if(!root.dataset.hal)root.dataset.hal='{hal}';"
    f"const KE={json.dumps(KE_HAL)};"
    "if(w.__pindahCekBuah)d.removeEventListener('click',w.__pindahCekBuah,true);"
    "w.__pindahCekBuah=e=>{const c=e.target.closest('[class*=\"st-key-menu_\"],[class*=\"st-key-ke_\"]');"
    "if(!c||!e.target.closest('button'))return;"
    "const m=c.className.match(/st-key-menu_(?:b_)?(cek|riwayat|tentang)\\b/),k=c.className.match(/st-key-(ke_\\w+)/);"
    "const h=m?m[1]:(k?KE[k[1]]:null);if(!h)return;"
    "e.preventDefault();e.stopPropagation();e.stopImmediatePropagation();"
    "root.dataset.hal=h;"
    "const mm=d.querySelector('[data-testid=\"stMain\"]');if(mm)mm.scrollTo({top:0});"
    # tutup menu burger kalau sedang terbuka
    "if(d.querySelector('[data-testid=\"stPopoverBody\"]'))d.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',code:'Escape',keyCode:27,bubbles:true}));"
    "};"
    "d.addEventListener('click',w.__pindahCekBuah,true);"
    # hentikan animasi kebun, buah melayang, dan ikon upload selama tidak terlihat di layar
    "if(w.__diamCekBuah)w.__diamCekBuah.disconnect();"
    "w.__diamCekBuah=new w.IntersectionObserver(es=>es.forEach(x=>x.target.classList.toggle('diam',!x.isIntersecting)));"
    "const pasang=()=>d.querySelectorAll('.kaki,.basket,.up-icons').forEach(el=>w.__diamCekBuah.observe(el));"
    "pasang();setTimeout(pasang,1500);</script>",
    height=0)

# kepala halaman: logo di kiri, menu berbentuk pil di kanan
with st.container(key="navbar"):
    kiri, kanan = st.columns([1, 1.1], vertical_alignment="center")
    kiri.markdown(f'<div class="brand">{ikon("orange", 30)}{ikon("apple", 30)}<span>Cek Buah</span></div>',
                  unsafe_allow_html=True)
    with kanan:
        with st.container(key="navmenu"):
            menu = st.columns([1, 1, 1.25], gap="small")
            for col, (k, (judul, _)) in zip(menu, HALAMAN.items()):
                with col.container(key=f"nav_{k}"):
                    tombol_ke(k, judul, f"menu_{k}")
        # layar sempit: menu dilipat ke tombol burger di samping logo
        with st.container(key="burger"):
            with st.popover("Menu", icon=":material/menu:", key="pop_menu"):
                for k, (judul, _) in HALAMAN.items():
                    with st.container(key=f"bnav_{k}"):
                        tombol_ke(k, judul, f"menu_b_{k}")
st.session_state.hal_aktif = hal
for k, (_, isi) in HALAMAN.items():
    with st.container(key=f"hal_{k}"):
        isi()
# kebun + footer selebar layar; pohonnya cuma di halaman Cek foto
html('<div class="kaki"><div class="kebun-cek">' + kebun(pohon_tampil=True) + '</div><div class="kebun-lain">' + kebun(pohon_tampil=False) + '</div>'
     + '<div class="foot"><div class="foot-in"><span>' + "".join(ikon(k, 22) for k in BUAH) + '</span>'
     'Klasifikasi jenis &amp; kualitas buah · dataset FruitNet · CNN custom dan MobileNetV2 · Grad-CAM</div></div></div>')
